import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATASET_PATH  = "amazon_products.json"
INDEX_PATH    = "faiss.index"
METADATA_PATH = "documents.json"
BI_ENCODER    = "all-MiniLM-L6-v2"

MOCK_PRODUCTS = [
    {"doc_id": "B001", "title": "Wireless Noise-Cancelling Headphones",          "description": "Over-ear Bluetooth headphones with active noise cancellation, 30-hour battery, and premium sound quality for music and calls."},
    {"doc_id": "B002", "title": "Mechanical Gaming Keyboard",                     "description": "TKL layout with Cherry MX Red switches, RGB backlighting, and N-key rollover for competitive gaming."},
    {"doc_id": "B003", "title": "4K Ultra HD Smart TV 55 inch",                  "description": "QLED display with HDR10+, built-in Alexa, and 120Hz refresh rate for cinematic home entertainment."},
    {"doc_id": "B004", "title": "USB-C Laptop Charging Hub",                     "description": "7-in-1 docking station with HDMI 4K output, 100W power delivery, SD card reader, and three USB-A ports."},
    {"doc_id": "B005", "title": "True Wireless Earbuds",                         "description": "Compact in-ear earphones with active noise cancellation, 8-hour playtime, wireless charging case, and IPX5 water resistance."},
    {"doc_id": "B006", "title": "Portable Bluetooth Speaker",                    "description": "360-degree sound, waterproof IPX7 rating, 24-hour battery, and built-in microphone for outdoor adventures."},
    {"doc_id": "B007", "title": "Curved Gaming Monitor 27 inch",                 "description": "1440p resolution, 165Hz refresh rate, 1ms response time, and AMD FreeSync Premium for immersive gameplay."},
    {"doc_id": "B008", "title": "Wireless Ergonomic Mouse",                      "description": "Sculpted right-hand design with silent clicks, 2.4GHz wireless, 18-month battery life, and adjustable DPI up to 4000."},
    {"doc_id": "B009", "title": "Webcam 1080p HD with Ring Light",               "description": "Full HD 30fps video, built-in ring light with adjustable brightness, dual microphones, and plug-and-play USB connection."},
    {"doc_id": "B010", "title": "Smart Home Security Camera",                    "description": "Indoor 2K camera with motion detection, two-way audio, night vision, and cloud or local SD card storage."},
    {"doc_id": "K001", "title": "Stainless Steel Instant Pot Pressure Cooker",   "description": "7-in-1 multi-cooker: pressure cooker, slow cooker, rice cooker, steamer, saute pan, yogurt maker, and warmer."},
    {"doc_id": "K002", "title": "Cold Brew Coffee Maker",                        "description": "1-litre glass pitcher with fine mesh filter, makes smooth low-acid cold brew concentrate in 12-24 hours."},
    {"doc_id": "K003", "title": "Digital Kitchen Scale",                         "description": "Precision 0.1g graduations, 5kg capacity, tare function, and backlit LCD — ideal for baking and coffee brewing."},
    {"doc_id": "K004", "title": "Non-Stick Cast Iron Skillet 12 inch",           "description": "Pre-seasoned cast iron with ergonomic handle, oven-safe to 500F, compatible with all cooktops including induction."},
    {"doc_id": "K005", "title": "High-Speed Countertop Blender",                 "description": "1500W motor, BPA-free 64oz pitcher, variable speed dial with pulse, crushes ice and blends smoothies silently."},
    {"doc_id": "K006", "title": "Electric Spice and Coffee Grinder",             "description": "Stainless steel blades, 70g capacity, one-touch operation, removable grinding bowl for easy cleaning."},
    {"doc_id": "K007", "title": "Silicone Baking Mat Set",                       "description": "Set of 2 non-stick reusable mats, fits half-sheet pans, heat resistant to 480F, BPA-free and dishwasher safe."},
    {"doc_id": "K008", "title": "Vacuum Insulated French Press",                 "description": "Double-wall stainless steel, keeps coffee hot for 4 hours, 1-litre capacity, includes coarse-grind guide."},
    {"doc_id": "K009", "title": "Digital Meat Thermometer",                      "description": "Instant-read probe with 2-second response, foldable design, magnetic back, and backlit display for grilling."},
    {"doc_id": "K010", "title": "Mandoline Slicer with Safety Gloves",           "description": "Adjustable thickness from 0.5-9mm, five interchangeable blades, includes cut-resistant gloves and food holder."},
    {"doc_id": "L001", "title": "Clean Code: A Handbook of Agile Software Craftsmanship", "description": "Robert C. Martin's guide to writing readable, maintainable code — naming conventions, functions, testing, and refactoring."},
    {"doc_id": "L002", "title": "Designing Data-Intensive Applications",         "description": "Martin Kleppmann's deep dive into distributed systems, databases, stream processing, and reliable data pipelines."},
    {"doc_id": "L003", "title": "The Pragmatic Programmer",                      "description": "Career-long advice for software engineers on automation, DRY principles, debugging, and building adaptable systems."},
    {"doc_id": "L004", "title": "Atomic Habits",                                 "description": "James Clear's framework for building good habits and breaking bad ones through tiny, compounding daily improvements."},
    {"doc_id": "L005", "title": "Python Crash Course 3rd Edition",               "description": "Beginner-friendly introduction to Python covering variables, lists, functions, OOP, and three real-world projects."},
    {"doc_id": "L006", "title": "Hands-On Machine Learning with Scikit-Learn and TensorFlow", "description": "Aurelien Geron's practical guide to ML algorithms, neural networks, CNNs, RNNs, and deployment with TensorFlow 2."},
    {"doc_id": "L007", "title": "Deep Learning for Coders with fastai",          "description": "Jeremy Howard's top-down approach to deep learning using the fastai library, covering vision, NLP, and tabular models."},
    {"doc_id": "L008", "title": "The Art of War",                                "description": "Sun Tzu's ancient treatise on military strategy, widely applied to business, negotiation, and competitive decision-making."},
    {"doc_id": "L009", "title": "Sapiens: A Brief History of Humankind",         "description": "Yuval Noah Harari traces the cognitive, agricultural, scientific, and industrial revolutions that shaped modern civilisation."},
    {"doc_id": "L010", "title": "Introduction to Algorithms (CLRS)",             "description": "Comprehensive textbook covering sorting, graph algorithms, dynamic programming, and complexity analysis with rigorous proofs."},
    {"doc_id": "S001", "title": "Adjustable Dumbbell Set 5-52.5 lbs",            "description": "Replaces 15 pairs of dumbbells, dial-select weight adjustment in 2.5lb increments, compact tray storage."},
    {"doc_id": "S002", "title": "Yoga Mat Non-Slip Extra Thick 6mm",             "description": "TPE foam, double-layer texture for grip, alignment lines, carrying strap included, 183x61cm."},
    {"doc_id": "S003", "title": "Resistance Bands Set 5 Levels",                 "description": "Natural latex loop bands in 10-50lb resistance, colour-coded, includes mesh carry bag and exercise guide."},
    {"doc_id": "S004", "title": "Hydration Running Vest 10L",                    "description": "Lightweight trail vest with 2L bladder, chest straps, reflective strips, multiple pockets for gels and phone."},
    {"doc_id": "S005", "title": "GPS Sports Smartwatch",                         "description": "Multi-sport tracking with built-in GPS, heart rate, SpO2, sleep monitoring, 7-day battery, and 5ATM water resistance."},
    {"doc_id": "S006", "title": "Foam Roller High-Density 18 inch",              "description": "Extra-firm EVA foam for deep tissue myofascial release, trigger point therapy, and post-workout recovery."},
    {"doc_id": "S007", "title": "Jump Rope Speed Cable",                         "description": "Weighted handles, 3mm steel cable, adjustable length, ball-bearing rotation for double-unders and CrossFit."},
    {"doc_id": "S008", "title": "Camping Hammock Lightweight Nylon",             "description": "210T ripstop nylon, 400lb capacity, sets up in 5 minutes, includes tree-friendly straps, weighs only 450g."},
    {"doc_id": "S009", "title": "Trekking Poles Collapsible Carbon",             "description": "100% carbon fibre, folds to 38cm, anti-shock system, comfortable cork grips, compatible with snow baskets."},
    {"doc_id": "S010", "title": "Spin Bike Magnetic Resistance",                 "description": "Belt-driven magnetic resistance, 40lb flywheel, LCD monitor, adjustable seat and handlebars, tablet holder."},
    {"doc_id": "C001", "title": "Men's Merino Wool Base Layer",                  "description": "100% merino wool long-sleeve top, odour-resistant, moisture-wicking, temperature-regulating, machine washable."},
    {"doc_id": "C002", "title": "Women's Packable Down Jacket",                  "description": "700-fill RDS down, packs into its own chest pocket, DWR water-repellent finish, 4 colours, sizes XS-XL."},
    {"doc_id": "C003", "title": "Leather Bifold Wallet Slim",                    "description": "Full-grain vegetable-tanned leather, RFID blocking, 6 card slots, transparent ID window, minimalist profile."},
    {"doc_id": "C004", "title": "Polarised Sunglasses UV400",                    "description": "TR90 lightweight frame, polarised TAC lenses, blocks 100% UVA/UVB, suitable for driving and outdoor sports."},
    {"doc_id": "C005", "title": "Running Shoes Lightweight Mesh",                "description": "Breathable flyknit upper, responsive foam midsole, rubber outsole with flex grooves, 8mm heel-to-toe drop."},
    {"doc_id": "C006", "title": "Wool Beanie Hat Unisex",                        "description": "100% Merino wool, ribbed knit, double-layer construction for extra warmth, one-size-fits-most."},
    {"doc_id": "C007", "title": "Canvas Backpack 30L",                           "description": "Waxed canvas with leather trim, laptop sleeve, water bottle pocket, top grab handle, padded straps."},
    {"doc_id": "C008", "title": "Athletic Compression Shorts",                   "description": "4-way stretch nylon-spandex, flatlock seams, 7-inch inseam, moisture management, inner phone pocket."},
    {"doc_id": "C009", "title": "Stainless Steel Watch Minimalist",              "description": "Sapphire crystal glass, 316L steel case and bracelet, 50m water resistance, Japanese quartz movement."},
    {"doc_id": "C010", "title": "Merino Wool Crew Neck Sweater",                 "description": "Extra-fine 17.5 micron Merino, relaxed fit, ribbed cuffs and hem, available in 8 classic colours."},
]


def generate_mock_dataset(path: str, products: list) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(products, fh, indent=2, ensure_ascii=False)
    print(f"[dataset] Saved {len(products)} products -> {path}")


def build_text_field(doc: dict) -> str:
    return f"{doc['title']}. {doc['description']}"


def main() -> None:
    if not os.path.exists(DATASET_PATH):
        print("[dataset] Generating mock Amazon product dataset ...")
        generate_mock_dataset(DATASET_PATH, MOCK_PRODUCTS)

    with open(DATASET_PATH, "r", encoding="utf-8") as fh:
        products = json.load(fh)

    print(f"[dataset] Loaded {len(products)} products.")

    documents = []
    texts = []
    for idx, product in enumerate(products):
        text = build_text_field(product)
        documents.append({
            "faiss_id":    idx,
            "doc_id":      product["doc_id"],
            "title":       product["title"],
            "description": product["description"],
            "text":        text,
        })
        texts.append(text)

    print(f"\n[encoder] Loading Bi-Encoder: {BI_ENCODER}")
    model = SentenceTransformer(BI_ENCODER)

    print(f"[encoder] Encoding {len(texts)} documents (batch_size=64) ...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    print(f"[encoder] Embedding matrix shape: {embeddings.shape}")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype(np.float32))
    print(f"[faiss]   Index trained: {index.is_trained}  |  Vectors stored: {index.ntotal}")

    faiss.write_index(index, INDEX_PATH)
    print(f"[faiss]   Saved index -> {INDEX_PATH}")

    with open(METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(documents, fh, indent=2, ensure_ascii=False)
    print(f"[meta]    Saved document store -> {METADATA_PATH}")
    print("\n[done]  Index build complete. Run 2_search_engine.py to query.")


if __name__ == "__main__":
    main()
