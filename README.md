# baisapp.com — Local AI Shopping & Support Chatbot Demo

A fully local shopping assistant and customer-support chatbot for **baisapp.com**, an online
store in Oman. **FastAPI** serves the web chat UI, and a custom tool-calling agent loop talks to
**Ollama** (`qwen2.5:7b`). "Bais", the assistant, searches a 33-product catalog and shows product
photos as cards in the chat. It also handles orders, payments and cancellations. Data lives in
plain JSON files and the product images are stored locally. There is no database and no cloud API.

```
demo-1/
├── app.py              # FastAPI server, tools, agent loop
├── requirements.txt
├── data/
│   ├── products.json   # 33-product catalog (price, sale price, stock, rating, image…)
│   ├── orders.json     # 8 sample orders linked to catalog products (cancel_order writes here)
│   └── payments.json   # 8 matching payment records
└── static/
    ├── index.html      # WhatsApp-style chat UI with product cards (dark/light)
    └── products/       # product photos (P-1001.webp … P-1033.webp)
```

## Prerequisites

- Python 3.10+
- Ollama running locally, with the model pulled:

```bash
ollama serve            # skip if Ollama is already running (e.g. the desktop app)
ollama pull qwen2.5:7b
```

## Run it

```bash
cd /Users/rusiru/rusiru/AI-chatbot/demo-1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Open **http://localhost:8000**.

The next time you run it, you only need:

```bash
cd /Users/rusiru/rusiru/AI-chatbot/demo-1 && source .venv/bin/activate && uvicorn app:app --port 8000
```

Optional overrides:

```bash
OLLAMA_URL=http://localhost:11434 OLLAMA_MODEL=qwen2.5:7b uvicorn app:app --port 8000
```

## How it works

1. The browser POSTs `{message, session_id}` to `/api/chat`.
2. The server sends the **system prompt, session history, user message and the `tools` schema**
   to Ollama `POST /api/chat` with `stream: false`.
3. If Ollama returns `tool_calls`, the matching Python function runs against the JSON files.
   The result is appended as a `role: "tool"` message, and Ollama is called again. This repeats
   (up to 6 rounds) until the model returns a plain-text answer.
4. While this runs, the server streams progress events (NDJSON) to the browser. That is how the
   UI shows live badges such as *"Checking order database..."* while a tool is running.

### Tools

| Tool | Reads/Writes | Behaviour |
|---|---|---|
| `search_products(query?, category?, max_price?, in_stock_only?)` | `products.json` | Keyword and synonym search ("phone", "headphones", "perfume"…). Words like "sale" or "deals" return discounted items only. Returns up to 6 matches |
| `get_product_details(product_id)` | `products.json` | Full product info: description, warranty, return policy, stock |
| `list_categories()` | `products.json` | Store departments and product counts |
| `get_order_details(order_id)` | `orders.json` | Returns the order, or `Order not found` |
| `get_payment_status(order_id)` | `payments.json` | Returns the payment record for that order |
| `cancel_order(order_id)` | `orders.json` (writes) | Cancels only `Processing` orders. Refuses `Shipped`, `Delivered` and already-`Cancelled` orders and explains why |

Order IDs are normalised, so `ord101`, `101` and `ORD 101` all become `ORD-101`. Product IDs
work the same way (`p1007` becomes `P-1007`).

Before a tool result goes to the model, the server removes image paths and formats prices as
`"18.900 OMR"`. Without this, a 7B model tends to get the decimals wrong. The browser still
receives the full result, including images, and draws the product cards from it.

### Store policies (in the system prompt)

Free delivery over 20 OMR, otherwise 1.500 OMR. Muscat delivery takes 1–2 days and other cities
2–4. Returns are free within 14 days, except beauty and fragrance items, which can't be returned
once opened.

### Grounding guardrail

A 7B model sometimes answers from earlier turns of the conversation instead of calling a tool.
It can even claim an order was cancelled when it wasn't. To prevent this: if the user's message
contains an order ID (or a product ID like `P-1007`) and the model used no tool in that turn,
the server runs the tool itself and feeds the result back to the model.

- Clear imperative cancel requests ("Cancel ORD-105") run `cancel_order`. The tool still
  enforces the Processing-only rule.
- Everything else, including "Can I cancel…?" and "Don't cancel…", runs only a read-only lookup.

Look for `[guard]` and `[tool]` lines in the server log to see what ran.

## UI features

- Sample prompt buttons across the top
- **Product cards** with photo, brand, price, sale badge (-10%), rating and stock level
  ("Only 3 left", "Sold out"). Tapping a card asks the assistant about that product.
- Order lookups show the ordered item's photo
- Live tool-status badge, plus a 🔧 tag on each reply showing which tools were used
- **Reset Chat** clears the server-side session history
- **Reset Data** restores `orders.json` to its original state. On first start the app saves a
  copy to `data/orders.seed.json`, so you can test cancellations again.
- 🌓 toggles dark/light mode. A health dot shows whether Ollama and the model are reachable.

## Sample data

### Catalog (33 products, `data/products.json`)

| Category | Products |
|---|---|
| Smartphones | P-1001 iPhone 13 Pro · P-1002 Galaxy S10 · P-1003 Oppo F19 Pro+ · P-1004 Realme C35 *(sale)* |
| Tablets | P-1005 iPad mini · P-1006 Galaxy Tab S8+ *(out of stock)* |
| Laptops | P-1007 MacBook Pro 14" · P-1008 Dell XPS 13 *(sale)* · P-1009 Lenovo Yoga 920 *(3 left)* |
| Audio | P-1010 AirPods · P-1011 AirPods Max · P-1012 Beats Flex *(sale)* · P-1013 HomePod mini |
| Wearables / Accessories | P-1014 Apple Watch S4 · P-1015 MagSafe Battery · P-1016 20W Charger |
| Home & Kitchen | P-1017 Microwave *(sale)* · P-1018 Blender · P-1019 Hand Blender · P-1020 Electric Stove *(out of stock)* · P-1021 Table Lamp · P-1022 Knoll Chair |
| Fashion | P-1023 Air Jordan 1 · P-1024 Puma Future Rider · P-1025 Heshe Leather Bag · P-1026 Sunglasses · P-1027 Leather Watch |
| Beauty & Fragrance | P-1028 CK One · P-1029 Dior J'adore · P-1030 Olay Body Wash |
| Sports | P-1031 Tennis Racket · P-1032 Football · P-1033 Cricket Bat |

Product photos are from the public [DummyJSON](https://dummyjson.com) sample catalog. They are
downloaded into `static/products/`, so the demo runs offline.

### Orders

| Order | Customer | Item | OMR | Status | City | Payment |
|---|---|---|---|---|---|---|
| ORD-101 | Ahmed Al-Balushi | Samsung Galaxy S10 | 239.500 | Delivered | Muscat | Card · Paid |
| ORD-102 | Fatma Al-Harthy | Bais Home Microwave Oven 25L | 34.500 | Shipped | Salalah | Bank Transfer · Paid |
| ORD-103 | Said Al-Rawahi | Knoll Saarinen Executive Chair | 189.000 | Processing | Sohar | Cash on Delivery · Pending |
| ORD-104 | Maryam Al-Lawati | Apple AirPods (2nd Gen) | 48.500 | Cancelled | Nizwa | Card · Refunded |
| ORD-105 | Khalid Al-Siyabi | Dell XPS 13 (9300) | 549.000 | Processing | Muscat | Bank Transfer · Pending |
| ORD-106 | Aisha Al-Hinai | Dior J'adore EDP ×2 | 69.000 | Delivered | Sur | Card · Paid |
| ORD-107 | Hamed Al-Maskari | Nike Air Jordan 1 | 57.500 | Shipped | Muscat | Cash on Delivery · Pending |
| ORD-108 | Noor Al-Busaidi | Apple iPhone 13 Pro | 389.000 | Processing | Ibri | Card · Paid |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Chat UI |
| POST | `/api/chat` | `{message, session_id?}` → NDJSON event stream |
| POST | `/api/reset` | `{session_id}` → clear chat history |
| POST | `/api/reset-data` | Restore `orders.json` from the seed copy |
| GET | `/api/products` | Full product catalog |
| GET | `/api/orders` | Current orders (for debugging) |
| GET | `/api/health` | Ollama / model availability |

Quick terminal test:

```bash
curl -N http://localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"message":"Where is order ORD-101?","session_id":"test"}'
```

## Troubleshooting

- **"Cannot reach Ollama"**: start it with `ollama serve`, then check with `curl http://localhost:11434/api/tags`.
- **"model not found"**: run `ollama pull qwen2.5:7b`.
- **Port 8000 in use**: run `uvicorn app:app --port 8001` and open that port instead.
- **First reply is slow**: Ollama is loading the model into memory. Later replies are faster.
