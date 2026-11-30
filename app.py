"""
baisapp.com — Local AI Customer Support Chatbot Demo

FastAPI server + custom tool-calling agent loop on top of a local Ollama
instance (qwen2.5:7b). The product catalog, orders and payments live in
local JSON files; product images are served from static/products/.

Run:  uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
ORDERS_FILE = DATA_DIR / "orders.json"
PAYMENTS_FILE = DATA_DIR / "payments.json"
PRODUCTS_FILE = DATA_DIR / "products.json"
ORDERS_SEED_FILE = DATA_DIR / "orders.seed.json"  # pristine copy for "Reset Data"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
MAX_TOOL_ROUNDS = 6        # safety cap on agent loop iterations
MAX_HISTORY_MESSAGES = 40  # keep context small for a 7B model

SYSTEM_PROMPT = (
    "You are Bais, the friendly shopping and support assistant for baisapp.com, an online "
    "store in Oman selling smartphones, tablets, laptops, audio, wearables, accessories, "
    "home & kitchen appliances, fashion, beauty & fragrance and sports gear. "
    "You help customers discover products and you handle order support. "
    "Always use your tools to look up real catalog, order and payment data. "
    "Never invent products, prices, stock levels or order statuses. "
    "Keep answers clear, warm and concise.\n\n"
    "Store policies:\n"
    "- Free delivery across Oman on orders over 20 OMR; otherwise a 1.500 OMR delivery fee.\n"
    "- Delivery: Muscat 1-2 business days, other cities 2-4 business days.\n"
    "- 14-day free returns on unused items. Beauty & fragrance items cannot be returned once opened.\n"
    "- Payment by card, bank transfer or cash on delivery.\n\n"
    "Tool usage rules:\n"
    "- Shopping questions (looking for a product, comparing, price ranges, 'do you have...') "
    "-> search_products. Use the category or max_price arguments when the user gives them.\n"
    "- Product IDs look like P-1001. For questions about one product -> get_product_details.\n"
    "- 'What do you sell?' or browsing by department -> list_categories.\n"
    "- Order IDs look like ORD-101. Whenever the user's message mentions an order ID, "
    "immediately call the matching tool with that ID. Do not ask for the ID again.\n"
    "- Order status, item, price or delivery questions -> get_order_details.\n"
    "- Payment, refund or transaction questions -> get_payment_status.\n"
    "- When the user asks to cancel an order -> call cancel_order right away. "
    "The tool itself enforces the cancellation rules, so do not ask for confirmation.\n"
    "- Only ask for an order ID if the user truly has not provided one.\n\n"
    "Answer style:\n"
    "- Prices are in Omani Rial. Tools return them ready to show, like '48.500 OMR': "
    "copy them exactly, without adding 'OMR' or '$' again. "
    "If a product has compare_at_price_omr it is on sale: mention the saving.\n"
    "- When listing products, give each one's name, product ID, price and stock in one short line. "
    "The chat shows product photos automatically, so never write image paths or URLs.\n"
    "- If something is out of stock, say so and suggest an in-stock alternative from the results.\n"
    "- Report only facts returned by tools. If a tool finds nothing, tell the user.\n"
    "- You cannot place orders, add items to a cart or set stock alerts. To buy, customers "
    "tap the product card or visit baisapp.com. Never offer actions you have no tool for."
)

ORDER_ID_RE = re.compile(r"\bORD[-\s]?(\d+)\b", re.IGNORECASE)
PRODUCT_ID_RE = re.compile(r"\bP[-\s]?(\d{4})\b", re.IGNORECASE)

_file_lock = threading.RLock()  # re-entrant: cancel_order holds it across read+write

# --------------------------------------------------------------------------
# JSON storage helpers
# --------------------------------------------------------------------------
def _read_json(path: Path) -> list[dict[str, Any]]:
    with _file_lock, path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: list[dict[str, Any]]) -> None:
    """Atomic write: write to a temp file, then replace."""
    with _file_lock:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)


def normalize_order_id(raw: Any) -> str:
    """Accept 'ORD-101', 'ord101', '101', ' ORD 101 ' -> 'ORD-101'."""
    s = str(raw or "").strip().upper()
    m = re.search(r"(\d+)", s)
    return f"ORD-{m.group(1)}" if m else s


# --------------------------------------------------------------------------
# Backend tools
# --------------------------------------------------------------------------
def get_order_details(order_id: str) -> dict[str, Any]:
    oid = normalize_order_id(order_id)
    for order in _read_json(ORDERS_FILE):
        if order["order_id"] == oid:
            return {"found": True, "order": order}
    return {"found": False, "message": f"Order not found: no order with ID '{oid}' exists."}


def get_payment_status(order_id: str) -> dict[str, Any]:
    oid = normalize_order_id(order_id)
    for payment in _read_json(PAYMENTS_FILE):
        if payment["order_id"] == oid:
            return {"found": True, "payment": payment}
    return {"found": False, "message": f"No payment record found for order '{oid}'."}


def cancel_order(order_id: str) -> dict[str, Any]:
    oid = normalize_order_id(order_id)
    with _file_lock:
        return _cancel_locked(oid)


def _cancel_locked(oid: str) -> dict[str, Any]:
    orders = _read_json(ORDERS_FILE)
    order = next((o for o in orders if o["order_id"] == oid), None)
    if order is None:
        return {"success": False, "message": f"Order not found: no order with ID '{oid}' exists."}

    status = order["order_status"]
    if status == "Processing":
        order["order_status"] = "Cancelled"
        _write_json(ORDERS_FILE, orders)
        return {
            "success": True,
            "message": f"Order {oid} has been cancelled successfully.",
            "order": order,
        }
    if status == "Shipped":
        reason = ("The order has already been shipped and is on its way, so it can no "
                  "longer be cancelled. The customer can request a return after delivery.")
    elif status == "Delivered":
        reason = ("The order has already been delivered, so it cannot be cancelled. "
                  "The customer can request a return instead.")
    elif status == "Cancelled":
        reason = "The order is already cancelled. No further action is needed."
    else:
        reason = f"Orders with status '{status}' cannot be cancelled."
    return {"success": False, "current_status": status, "message": f"Cannot cancel {oid}. {reason}"}


# --------------------------------------------------------------------------
# Catalog tools
# --------------------------------------------------------------------------
# Everyday words customers use -> words that appear in the catalog.
_SYNONYMS = {
    "phone": "smartphones", "phones": "smartphones", "mobile": "smartphones", "iphone": "iphone",
    "tablet": "tablets", "ipad": "ipad", "laptop": "laptops", "notebook": "laptops",
    "computer": "laptops", "macbook": "macbook", "headphone": "audio", "headphones": "audio",
    "earphones": "earphones", "earbuds": "audio", "speaker": "audio", "watch": "watch",
    "smartwatch": "wearables", "perfume": "fragrance", "fragrances": "fragrance",
    "scent": "fragrance", "shoe": "trainers", "shoes": "fashion", "sneakers": "fashion",
    "bag": "bag", "handbag": "bag", "kitchen": "kitchen", "appliance": "kitchen",
    "appliances": "kitchen", "charger": "charger", "chair": "chair", "sport": "sports",
}
_STOPWORDS = {"a", "an", "the", "for", "me", "show", "some", "any", "do", "you", "have", "i",
              "want", "need", "looking", "under", "below", "best", "good", "cheap", "with",
              "and", "or", "of", "in", "to", "omr", "rial", "rials", "please", "buy", "sell"}


_SALE_WORDS = {"sale", "sales", "offer", "offers", "discount", "discounts", "discounted",
               "deal", "deals", "promo", "promotion", "promotions"}


def _norm_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def _product_card(p: dict[str, Any]) -> dict[str, Any]:
    """Compact product summary used in search results."""
    keys = ("product_id", "name", "brand", "category", "price_omr", "compare_at_price_omr",
            "in_stock", "stock_qty", "rating", "image")
    return {k: p[k] for k in keys if k in p}


def normalize_product_id(raw: Any) -> str:
    """Accept 'P-1001', 'p1001', '1001' -> 'P-1001'."""
    s = str(raw or "").strip().upper()
    m = re.search(r"(\d+)", s)
    return f"P-{m.group(1)}" if m else s


def list_categories() -> dict[str, Any]:
    counts: dict[str, int] = {}
    for p in _read_json(PRODUCTS_FILE):
        counts[p["category"]] = counts.get(p["category"], 0) + 1
    return {"categories": [{"name": c, "product_count": n} for c, n in counts.items()]}


def get_product_details(product_id: str) -> dict[str, Any]:
    pid = normalize_product_id(product_id)
    for p in _read_json(PRODUCTS_FILE):
        if p["product_id"] == pid:
            return {"found": True, "product": p}
    return {"found": False, "message": f"Product not found: no product with ID '{pid}' exists."}


def search_products(query: str = "", category: str = "", max_price: Any = None,
                    in_stock_only: Any = False, limit: int = 6) -> dict[str, Any]:
    products = _read_json(PRODUCTS_FILE)
    if category:
        cat = category.strip().lower()
        products = [p for p in products
                    if cat in p["category"].lower() or p["category"].lower().startswith(cat.rstrip("s"))]
    try:
        cap = float(max_price) if max_price not in (None, "") else None
    except (TypeError, ValueError):
        cap = None
    if cap is not None:
        products = [p for p in products if p["price_omr"] <= cap]
    if str(in_stock_only).lower() in ("true", "1", "yes"):
        products = [p for p in products if p["in_stock"]]

    raw_tokens = _norm_tokens(query or "")
    if any(t in _SALE_WORDS for t in raw_tokens):  # "on sale", "offers", "deals" -> discounted only
        products = [p for p in products if p.get("compare_at_price_omr")]
        raw_tokens = [t for t in raw_tokens if t not in _SALE_WORDS and t != "on"]
    tokens = [_SYNONYMS.get(t, t) for t in raw_tokens]
    if tokens:
        def score(p: dict[str, Any]) -> int:
            hay = " ".join([p["name"], p["brand"], p["category"], p["description"]]).lower()
            title = " ".join([p["name"], p["brand"], p["category"]]).lower()
            return sum((3 if t in title else 1) for t in tokens if t in hay or t.rstrip("s") in hay)
        scored = [(score(p), p) for p in products]
        best = max((sc for sc, _ in scored), default=0)
        products = [p for sc, p in sorted(scored, key=lambda x: -x[0]) if sc > 0 and sc >= best / 2]

    if not products:
        return {"found": False, "message": "No products matched that search.",
                "tip": "Try a broader search or call list_categories."}
    return {"found": True, "total_matches": len(products),
            "products": [_product_card(p) for p in products[:max(1, min(int(limit or 6), 10))]]}


TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "search_products": search_products,
    "get_product_details": get_product_details,
    "list_categories": list_categories,
    "get_order_details": get_order_details,
    "get_payment_status": get_payment_status,
    "cancel_order": cancel_order,
}

TOOL_STATUS_LABELS = {
    "search_products": "Searching the catalog...",
    "get_product_details": "Fetching product details...",
    "list_categories": "Loading store categories...",
    "get_order_details": "Checking order database...",
    "get_payment_status": "Checking payment records...",
    "cancel_order": "Processing cancellation request...",
}


def _order_id_tool(name: str, description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, formatted like 'ORD-101'.",
                    }
                },
                "required": ["order_id"],
            },
        },
    }


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search the baisapp.com product catalog. Returns matching products "
                           "with product ID, name, brand, category, price in OMR, sale price, "
                           "stock and rating. For discounted items put 'sale' in the query. "
                           "Only set category or max_price when the user mentions them.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "Keywords, e.g. 'wireless earphones' or 'samsung'."},
                    "category": {"type": "string",
                                 "description": "Optional category: Smartphones, Tablets, Laptops, "
                                                "Audio, Wearables, Accessories, Home & Kitchen, "
                                                "Fashion, Beauty & Fragrance, Sports."},
                    "max_price": {"type": "number", "description": "Optional maximum price in OMR."},
                    "in_stock_only": {"type": "boolean",
                                      "description": "Only return products that are in stock."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_details",
            "description": "Get full details for one product: description, price, sale price, "
                           "stock, rating, warranty and return policy.",
            "parameters": {
                "type": "object",
                "properties": {"product_id": {"type": "string",
                                              "description": "The product ID, like 'P-1001'."}},
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_categories",
            "description": "List the store's product categories and how many products each has.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    _order_id_tool(
        "get_order_details",
        "Look up an order by its order ID. Returns customer name, phone, item, "
        "amount in OMR, order status and delivery city.",
    ),
    _order_id_tool(
        "get_payment_status",
        "Look up the payment record for an order ID. Returns payment ID, method, "
        "payment status and transaction date.",
    ),
    _order_id_tool(
        "cancel_order",
        "Cancel an order. Only orders with status 'Processing' can be cancelled; "
        "Shipped or Delivered orders will be refused with an explanation.",
    ),
]


def execute_tool(name: str, arguments: Any) -> dict[str, Any]:
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return {"error": f"Unknown tool '{name}'."}
    if isinstance(arguments, str):  # some models return a JSON string
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return {"error": f"Invalid JSON arguments for '{name}': {arguments}"}
    if not isinstance(arguments, dict):
        arguments = {}
    params = inspect.signature(func).parameters
    required = [n for n, p in params.items() if p.default is inspect.Parameter.empty]
    missing = [n for n in required if n not in arguments]
    if missing:
        return {"error": f"Tool '{name}' requires: {', '.join(missing)}."}
    kwargs = {k: v for k, v in arguments.items() if k in params}  # drop invented args
    try:
        return func(**kwargs)
    except Exception as exc:  # never crash the agent loop on a tool error
        return {"error": f"Tool '{name}' failed: {exc}"}


def _for_model(value: Any) -> Any:
    """Shape tool results for the LLM: drop image paths (the UI renders photos) and format prices."""
    if isinstance(value, dict):
        # Pre-format OMR amounts as "18.900 OMR" so a small model keeps decimals and currency right.
        return {k: (f"{v:.3f} OMR" if k.endswith("_omr") and isinstance(v, (int, float)) else _for_model(v))
                for k, v in value.items() if k != "image"}
    if isinstance(value, list):
        return [_for_model(v) for v in value]
    return value


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------
SESSIONS: dict[str, list[dict[str, Any]]] = {}


async def call_ollama(client: httpx.AsyncClient, messages: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *messages],
        "tools": TOOLS_SCHEMA,
        "stream": False,
        "options": {"temperature": 0},
    }
    resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
    resp.raise_for_status()
    return resp.json()["message"]


_TEXT_CALL_RE = re.compile(r"\{[^{}]*\"name\"\s*:\s*\"(\w+)\"[^{}]*\"arguments\"\s*:\s*(\{[^{}]*\})[^{}]*\}")


def _parse_text_tool_calls(content: str) -> list[dict[str, Any]]:
    """Fallback: Qwen occasionally writes a tool call as JSON text in `content`
    (e.g. inside <tool_call> tags) instead of the native `tool_calls` field."""
    calls = []
    for name, args in _TEXT_CALL_RE.findall(content or ""):
        if name in TOOL_FUNCTIONS:
            try:
                calls.append({"function": {"name": name, "arguments": json.loads(args)}})
            except json.JSONDecodeError:
                pass
    return calls


def _event(kind: str, **data: Any) -> str:
    return json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n"


_CANCEL_RE = re.compile(r"\bcancel(l?ed|l?ing|lation)?\b", re.IGNORECASE)
_NOT_A_COMMAND_RE = re.compile(
    r"\b(don'?t|do not|not|never|no|won'?t|can i|could i|can you|is it possible|possible to|"
    r"how|why|what|when|whether|if)\b|\?",
    re.IGNORECASE,
)


def _guardrail_tool(user_message: str) -> str:
    """Pick the tool the server runs when the model skipped tools for a named order.

    - A clear imperative cancel request ("Cancel ORD-105", "please cancel ORD-105 too")
      runs cancel_order, which itself enforces the Processing-only rule.
    - Anything else (including "Can I cancel ...?" or "don't cancel ...") only ever
      runs a read-only lookup.
    """
    text = user_message.lower()
    if _CANCEL_RE.search(text) and not _NOT_A_COMMAND_RE.search(text):
        return "cancel_order"
    if any(w in text for w in ("pay", "paid", "refund", "transaction", "transfer", "card", "cash")):
        return "get_payment_status"
    return "get_order_details"


async def run_agent(session_id: str, user_message: str) -> AsyncIterator[str]:
    """Runs the tool-calling loop and yields NDJSON events for the UI."""
    history = SESSIONS.setdefault(session_id, [])
    working = list(history) + [{"role": "user", "content": user_message}]
    m = ORDER_ID_RE.search(user_message)
    mentioned_oid = f"ORD-{m.group(1)}" if m else None
    pm = PRODUCT_ID_RE.search(user_message)
    mentioned_pid = f"P-{pm.group(1)}" if pm else None
    tools_used_this_turn = False

    def save() -> None:
        SESSIONS[session_id] = working[-MAX_HISTORY_MESSAGES:]

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
            for _ in range(MAX_TOOL_ROUNDS):
                yield _event("status", text="Thinking...")
                msg = await call_ollama(client, working)
                tool_calls = msg.get("tool_calls") or _parse_text_tool_calls(msg.get("content", ""))

                # Guardrail: a 7B model sometimes answers from conversation memory
                # instead of calling a tool (and may even claim an action it never
                # took). If the user named an order and no tool ran this turn, the
                # server runs the right tool itself so the answer is grounded.
                if not tool_calls and mentioned_oid and not tools_used_this_turn:
                    forced = _guardrail_tool(user_message)
                    print(f"[guard] model skipped tools for {mentioned_oid}; forcing {forced}")
                    tool_calls = [{"function": {"name": forced,
                                                "arguments": {"order_id": mentioned_oid}}}]
                elif not tool_calls and mentioned_pid and not tools_used_this_turn:
                    print(f"[guard] model skipped tools for {mentioned_pid}; forcing get_product_details")
                    tool_calls = [{"function": {"name": "get_product_details",
                                                "arguments": {"product_id": mentioned_pid}}}]

                if not tool_calls:
                    answer = (msg.get("content") or "").strip() or \
                        "Sorry, I couldn't generate a response. Please try again."
                    working.append({"role": "assistant", "content": answer})
                    save()
                    yield _event("final", text=answer)
                    return

                working.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
                tools_used_this_turn = True
                for call in tool_calls:
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    yield _event("tool_call", name=name, arguments=args,
                                 text=TOOL_STATUS_LABELS.get(name, f"Running {name}..."))
                    result = execute_tool(name, args)
                    print(f"[tool] {name}({args}) -> {json.dumps(_for_model(result), ensure_ascii=False)[:300]}")
                    yield _event("tool_result", name=name, result=result)
                    working.append({
                        "role": "tool",
                        "tool_name": name,
                        "content": json.dumps(_for_model(result), ensure_ascii=False),
                    })

            save()
            yield _event("final", text="Sorry, I couldn't complete that request. Please try rephrasing.")
    except httpx.ConnectError:
        yield _event("error", text=f"Cannot reach Ollama at {OLLAMA_URL}. Is `ollama serve` running?")
    except httpx.HTTPStatusError as exc:
        yield _event("error", text=f"Ollama error {exc.response.status_code}: {exc.response.text[:300]}")
    except Exception as exc:
        yield _event("error", text=f"Unexpected error: {exc}")


# --------------------------------------------------------------------------
# Web app
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    if not ORDERS_SEED_FILE.exists():
        shutil.copyfile(ORDERS_FILE, ORDERS_SEED_FILE)
    yield


app = FastAPI(title="baisapp.com Shopping & Support Assistant", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ResetRequest(BaseModel):
    session_id: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    session_id = req.session_id or str(uuid.uuid4())
    message = req.message.strip()

    async def stream() -> AsyncIterator[str]:
        yield _event("session", session_id=session_id)
        if not message:
            yield _event("error", text="Please type a message.")
            return
        async for chunk in run_agent(session_id, message):
            yield chunk

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/reset")
def reset(req: ResetRequest) -> JSONResponse:
    if req.session_id:
        SESSIONS.pop(req.session_id, None)
    return JSONResponse({"ok": True})


@app.post("/api/reset-data")
def reset_data() -> JSONResponse:
    """Restore orders.json to its original state (handy after testing cancellations)."""
    if ORDERS_SEED_FILE.exists():
        _write_json(ORDERS_FILE, json.loads(ORDERS_SEED_FILE.read_text(encoding="utf-8")))
    return JSONResponse({"ok": True})


@app.get("/api/products")
def list_products() -> JSONResponse:
    return JSONResponse(_read_json(PRODUCTS_FILE))


@app.get("/api/orders")
def list_orders() -> JSONResponse:
    return JSONResponse(_read_json(ORDERS_FILE))


@app.get("/api/health")
async def health() -> JSONResponse:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            models = [m["name"] for m in r.json().get("models", [])]
        return JSONResponse({"ollama": True, "model": OLLAMA_MODEL,
                             "model_available": OLLAMA_MODEL in models})
    except Exception:
        return JSONResponse({"ollama": False, "model": OLLAMA_MODEL, "model_available": False})


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
