from __future__ import annotations
import csv, re, statistics, unicodedata
from pathlib import Path
import chromadb
from fastembed import TextEmbedding
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "data" / "source_document.pdf"
DB = ROOT / "chroma_db" / "w7d2_chunking"
OUT = ROOT / "results"
CSV_FILE = OUT / "W7D2_chunking_comparison.csv"
SOURCE = "SGDS_SWARM_Engineering_Report_Civil_Edition(4) (1).pdf"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 3

CONFIGS = [
    {"name": "small_180_30", "size": 180, "overlap": 30},
    {"name": "medium_700_120", "size": 700, "overlap": 120},
    {"name": "large_1600_250", "size": 1600, "overlap": 250},
]

QUESTIONS = [
    {"id": "Q1", "question": "ما الدور الذي تمثله كل طائرة داخل منظومة SGDS SWARM؟",
     "answer": "كل طائرة تمثل عقدة استشعار ومعالجة تنفذ الطيران وتستخلص المعلومات وتقيّم حالتها التشغيلية وتتبادل بيانات مختصرة وتتخذ قرارات محلية ضمن السياسات المحددة.",
     "evidence": [
         {"page": 3, "anchor": "عقدة استشعار ومعالجة"},
         {"page": 3, "anchor": "تنفيذ الطيران"},
         {"page": 3, "anchor": "استخلاص المعلومات"},
         {"page": 3, "anchor": "تقييم الحالة التشغيلية"},
         {"page": 3, "anchor": "تبادل بيانات مختصرة"},
         {"page": 3, "anchor": "اتخاذ قرارات محلية"},
     ]},
    {"id": "Q2", "question": "ما الطبقات الوظيفية العشر للمنظومة وما الطبقتان العرضيتان اللتان تغطيانها؟",
     "answer": "الطبقات الوظيفية العشر هي Airframe / Power / Mechanics وSensors & Payload وFlight Control وNavigation & Localization وCommunications وData Management وAI / Computer Vision وEvent & Decision Engine وFleet Management وUser Interface / Command Center. والطبقتان العرضيتان هما Cybersecurity وSafety / Reliability.",
     "evidence": [
         {"page": 8, "anchor": "Airframe / Power / Mechanics"},
         {"page": 8, "anchor": "Sensors & Payload"},
         {"page": 8, "anchor": "Flight Control"},
         {"page": 8, "anchor": "Navigation & Localization"},
         {"page": 8, "anchor": "Communications"},
         {"page": 8, "anchor": "Data Management"},
         {"page": 8, "anchor": "AI / Computer Vision"},
         {"page": 8, "anchor": "Event & Decision Engine"},
         {"page": 8, "anchor": "Fleet Management"},
         {"page": 8, "anchor": "User Interface / Command Center"},
         {"page": 9, "anchor": "Cybersecurity"},
         {"page": 9, "anchor": "Safety / Reliability"},
     ]},
    {"id": "Q3", "question": "لماذا لا يعتمد التقرير على عتبة بطارية ثابتة وما المدخلات المستخدمة لتقدير زمن المهمة الآمن؟",
     "answer": "لأن نسبة البطارية لا تمثل الاحتياطي نفسه في كل الظروف؛ ويتغير الاستهلاك حسب الحمولة والطقس والمسافة وحالة البطارية. ويعتمد التقدير على الطاقة المتبقية وطاقة العودة واحتياطي السلامة وتأثير الطقس وصحة البطارية واستهلاك الحمولة.",
     "evidence": [
         {"page": 13, "anchor": "لا تمثل مقدار الاحتياطي نفسه"},
         {"page": 13, "anchor": "عتبة ثابتة"},
         {"page": 13, "anchor": "الحمولة"},
         {"page": 13, "anchor": "الطقس"},
         {"page": 13, "anchor": "المسافة"},
         {"page": 13, "anchor": "حالة البطارية"},
         {"page": 13, "anchor": "Energy-Aware Mission Management"},
         {"page": 14, "anchor": "Remaining Energy"},
         {"page": 14, "anchor": "Return Energy"},
         {"page": 14, "anchor": "Safety Reserve"},
         {"page": 14, "anchor": "Weather Penalty"},
         {"page": 14, "anchor": "Battery Health"},
         {"page": 14, "anchor": "Payload Consumption"},
     ]},
    {"id": "Q4", "question": "ما المقاييس التشغيلية التي يوصي التقرير بتسجيلها بجانب mAP ولماذا؟",
     "answer": "يوصي التقرير بقياس الإنذارات الكاذبة ومعدل الإخفاق، وزمن الاستدلال ومعدل الإطارات واستهلاك الطاقة لكل استدلال ومعدل الاختناق الحراري؛ لأن mAP وحده لا يوضح الأداء التشغيلي وتكلفة تشغيل النموذج على العتاد.",
     "evidence": [
         {"page": 24, "anchor": "False Alerts/hour"},
         {"page": 24, "anchor": "Miss Rate"},
         {"page": 25, "anchor": "False Alarms per Operational Hour"},
         {"page": 25, "anchor": "Inference Latency"},
         {"page": 25, "anchor": "FPS"},
         {"page": 25, "anchor": "Watt/Inference"},
         {"page": 25, "anchor": "Thermal Throttling Rate"},
     ]},
    {"id": "Q5", "question": "كيف يتعامل النظام مع تراجع أداء إصدار نموذج جديد وكيف يراقب تغير البيانات؟",
     "answer": "يرصد Health Monitor تراجع الأداء ثم ينفذ Rollback للإصدار السابق. ويراقب Data Drift من خلال متوسط الثقة والاكتشافات غير المعروفة والإنذارات الكاذبة وتوزيع المشاهد وجودة الصور، ثم يطلب مراجعة النموذج عند اكتشاف الانحراف.",
     "evidence": [
         {"page": 26, "anchor": "Health monitor detects degradation"},
         {"page": 26, "anchor": "Rollback"},
         {"page": 26, "anchor": "Model v1.4 restored"},
         {"page": 27, "anchor": "Average confidence"},
         {"page": 27, "anchor": "Unknown detections"},
         {"page": 27, "anchor": "False alarms"},
         {"page": 27, "anchor": "Scene distribution"},
         {"page": 27, "anchor": "Image quality"},
         {"page": 27, "anchor": "Model Review Required"},
     ]},
    {"id": "Q6", "question": "ما الإجراءات المطلوبة لإدارة مفاتيح وحدات الأسطول وتأمين تحديثات البرامج؟",
     "answer": "يجب تحديد مسؤولية إنشاء المفاتيح وتوزيعها وتخزينها وصلاحيات الوصول إليها وتدويرها وإلغائها وإجراء التعامل مع فقدان الجهاز. والتحديث الآمن يمر بحزمة موقعة والتحقق من التوقيع والتوافق والتثبيت وفحص الصحة والاعتماد، مع الرجوع للإصدار السابق عند الفشل.",
     "evidence": [
         {"page": 32, "anchor": "إنشاء المفاتيح وتوزيعها"},
         {"page": 32, "anchor": "تخزين المفاتيح"},
         {"page": 32, "anchor": "صلاحيات الوصول"},
         {"page": 32, "anchor": "تدوير المفاتيح وإلغائها"},
         {"page": 32, "anchor": "فقدان طائرة"},
         {"page": 32, "anchor": "Certificate Revoked"},
         {"page": 32, "anchor": "Signed Package"},
         {"page": 32, "anchor": "Signature Verification"},
         {"page": 32, "anchor": "Compatibility Check"},
         {"page": 32, "anchor": "Install"},
         {"page": 32, "anchor": "Health Check"},
         {"page": 32, "anchor": "Commit"},
         {"page": 32, "anchor": "Rollback"},
     ]},
    {"id": "Q7", "question": "ما المبدأ الذي يجب أن يحكم تصرف الطائرة عند فقدان اتصال الشبكة؟",
     "answer": "فقدان الشبكة لا يعني فقدان الطائرة، ويجب أن تحتفظ كل طائرة بمنطق سلامة محلي وألا تنتظر أوامر الخادم عند انقطاع الاتصال.",
     "evidence": [
         {"page": 44, "anchor": "Loss of Network"},
         {"page": 44, "anchor": "Loss of Aircraft"},
         {"page": 44, "anchor": "Local Safety Logic"},
         {"page": 44, "anchor": "فقدان الاتصال"},
     ]},
    {"id": "Q8", "question": "ما التسليمات المطلوبة من فريق الذكاء الاصطناعي بخلاف ملف model.pt؟",
     "answer": "التسليمات الأربعة عشر هي Dataset specification وDataset version وLabel policy وTraining pipeline وEvaluation report وModel artifact وTensorRT artifact وBenchmark وInference service وEvent API وModel card وFailure cases وDrift monitor وRollback version.",
     "evidence": [
         {"page": 49, "anchor": "Dataset specification"},
         {"page": 49, "anchor": "Dataset version"},
         {"page": 49, "anchor": "Label policy"},
         {"page": 49, "anchor": "Training pipeline"},
         {"page": 49, "anchor": "Evaluation report"},
         {"page": 49, "anchor": "Model artifact"},
         {"page": 49, "anchor": "TensorRT artifact"},
         {"page": 49, "anchor": "Benchmark"},
         {"page": 49, "anchor": "Inference service"},
         {"page": 49, "anchor": "Event API"},
         {"page": 49, "anchor": "Model card"},
         {"page": 49, "anchor": "Failure cases"},
         {"page": 49, "anchor": "Drift monitor"},
         {"page": 49, "anchor": "Rollback version"},
     ]},
    {"id": "Q9", "question": "ما قيمة mAP التي حققها النموذج فعليًا في اختبار ميداني موثق على جهاز Jetson المستهدف؟",
     "answer": "لا يقدم المستند قيمة mAP موثقة لاختبار ميداني على جهاز Jetson المستهدف. يذكر مقاييس مطلوبة ومعايير قبول، وليس نتيجة اختبار فعلية.",
     "evidence": [], "absence_check": True},
    {"id": "Q10", "question": "كم رحلة اختبار ميداني مكتملة نُفذت فعليًا وما متوسط زمن الطيران المقاس بالدقائق؟",
     "answer": "لا يقدم المستند عدد رحلات اختبار ميداني مكتملة أو متوسط زمن طيران مقاسًا بالدقائق.",
     "evidence": [], "absence_check": True},
]

def norm(value):
    value = unicodedata.normalize("NFKC", value or "")
    value = "".join(c for c in value if unicodedata.category(c) != "Mn").replace("ـ", "")
    value = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", value)
    return re.sub(r"\s+", " ", value).casefold().strip()

def load_pages():
    if not PDF.exists():
        raise FileNotFoundError(f"ملف المصدر غير موجود: {PDF}\nضعي التقرير داخل data باسم source_document.pdf")
    reader = PdfReader(str(PDF))
    if len(reader.pages) < 5:
        raise ValueError("المستند أقل من خمس صفحات")
    pages = []
    for number, page in enumerate(reader.pages, 1):
        text = unicodedata.normalize("NFC", page.extract_text() or "")
        text = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            pages.append({"page": number, "text": text})
    if len(pages) < 5:
        raise ValueError(f"النص قابل للاستخراج من {len(pages)} صفحات فقط")
    return pages, len(reader.pages)

def split_chunks(pages, cfg):
    size, overlap = cfg["size"], cfg["overlap"]
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk Size وOverlap غير صالحين")
    chunks, step = [], size - overlap
    for page in pages:
        start = index = 0
        while start < len(page["text"]):
            part = page["text"][start:start + size].strip()
            if part:
                chunks.append({
                    "id": f"{cfg['name']}_p{page['page']:03d}_c{index:04d}",
                    "text": part,
                    "meta": {"source_file": SOURCE, "page_number": int(page["page"]),
                             "chunk_index": int(index), "chunk_size_chars": int(size),
                             "overlap_chars": int(overlap), "chunking_method": "fixed_character_per_page"}
                })
                index += 1
            if start + size >= len(page["text"]):
                break
            start += step
    return chunks

def validate_ground_truth(pages):
    page_text = {p["page"]: norm(p["text"]) for p in pages}
    missing = []
    for q in QUESTIONS:
        for item in q["evidence"]:
            expected_page = item["page"]
            anchor = item["anchor"]
            if expected_page not in page_text or norm(anchor) not in page_text[expected_page]:
                missing.append(f'{q["id"]}: page {expected_page}: {anchor}')
    if missing:
        details = "\n".join(f"  - {item}" for item in missing)
        raise ValueError("Ground Truth anchors not found in their expected PDF pages:\n" + details)
    total = sum(len(q["evidence"]) for q in QUESTIONS)
    print(f"[GROUND TRUTH] Verified {total} anchors across {sum(bool(q['evidence']) for q in QUESTIONS)} answerable questions.")

def index_chunks(collection, model, chunks):
    for start in range(0, len(chunks), 64):
        batch = chunks[start:start + 64]
        vectors = [v.tolist() for v in model.embed([x["text"] for x in batch])]
        collection.upsert(ids=[x["id"] for x in batch],
                          documents=[x["text"] for x in batch],
                          metadatas=[x["meta"] for x in batch], embeddings=vectors)

def retrieve(collection, model, q):
    vector = next(model.embed([q["question"]])).tolist()
    result = collection.query(query_embeddings=[vector], n_results=min(TOP_K, collection.count()),
                              include=["documents", "metadatas", "distances"])
    hits = []
    for rank, (cid, doc, meta, distance) in enumerate(
        zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]), 1):
        hits.append({"rank": rank, "id": cid, "doc": doc, "meta": meta, "distance": float(distance)})

    metadata_ok = all(
        h["meta"].get("source_file") == SOURCE
        and isinstance(h["meta"].get("page_number"), int)
        and h["meta"]["page_number"] > 0
        for h in hits
    )

    evidence = []
    for item in q["evidence"]:
        expected = norm(item["anchor"])
        match = next(
            (hit for hit in hits
             if hit["meta"].get("page_number") == item["page"]
             and expected in norm(hit["doc"])),
            None
        )
        evidence.append({
            "anchor": item["anchor"],
            "page": item["page"],
            "found": match is not None,
            "rank": match["rank"] if match else None,
            "chunk_id": match["id"] if match else None,
        })

    if q.get("absence_check"):
        status, coverage = "ABSENCE_CHECK", None
    else:
        found = sum(item["found"] for item in evidence)
        coverage = found / len(evidence) if evidence else 0.0
        status = "YES" if found == len(evidence) else ("PARTIAL" if found else "NO")

    return {"hits": hits, "metadata_ok": metadata_ok, "evidence": evidence,
            "status": status, "coverage": coverage}


def main():
    OUT.mkdir(exist_ok=True)
    DB.mkdir(parents=True, exist_ok=True)
    pages, page_count = load_pages()
    validate_ground_truth(pages)
    print(f"[SOURCE] PDF pages={page_count} | text pages={len(pages)}")
    print(f"[MODEL] Loading {MODEL}; first run may download model files")
    model = TextEmbedding(model_name=MODEL)
    client = chromadb.PersistentClient(path=str(DB))
    rows, stats = [], {}

    for cfg in CONFIGS:
        chunks = split_chunks(pages, cfg)
        try:
            client.delete_collection(name=cfg["name"])
        except Exception:
            pass
        col = client.create_collection(name=cfg["name"], metadata={"hnsw:space": "cosine"})
        index_chunks(col, model, chunks)
        print(f"\n[CONFIG] {cfg['name']} size={cfg['size']} overlap={cfg['overlap']} chunks={col.count()}")

        complete = partial = failed = 0
        total_expected = total_found = 0
        question_coverages, first_ranks = [], []

        for q in QUESTIONS:
            r = retrieve(col, model, q)
            if q["evidence"]:
                expected_count = len(r["evidence"])
                found_count = sum(item["found"] for item in r["evidence"])
                total_expected += expected_count
                total_found += found_count
                question_coverages.append(r["coverage"])

                if r["status"] == "YES":
                    complete += 1
                elif r["status"] == "PARTIAL":
                    partial += 1
                else:
                    failed += 1

                found_ranks = [item["rank"] for item in r["evidence"] if item["found"]]
                if found_ranks:
                    first_ranks.append(min(found_ranks))

            top_pages = " > ".join(f"p.{h['meta'].get('page_number', '?')}" for h in r["hits"])
            if r["evidence"]:
                order = "; ".join(
                    f'{item["anchor"]}→#{item["rank"]}' if item["found"]
                    else f'{item["anchor"]}→missing'
                    for item in r["evidence"]
                )
            else:
                order = "معلومة غير موثقة؛ مراجعة غيابها منفصلة"

            expected = "; ".join(f'p.{item["page"]}: {item["anchor"]}' for item in q["evidence"])
            if not expected:
                expected = "ABSENCE_CHECK"

            rows.append({
                "qid": q["id"], "question": q["question"], "config": cfg["name"],
                "size": cfg["size"], "overlap": cfg["overlap"],
                "expected": expected, "status": r["status"], "order": order,
                "top_pages": top_pages, "metadata": r["metadata_ok"],
                "hits": r["hits"], "evidence": r["evidence"],
            })
            print(f"  {q['id']} [{r['status']}] | top3={top_pages or 'no hits'} | metadata={'OK' if r['metadata_ok'] else 'ERROR'}"
                  + (f" | evidence={sum(x['found'] for x in r['evidence'])}/{len(r['evidence'])}"
                     if r["evidence"] else ""))

        overall_coverage = total_found / total_expected if total_expected else 0.0
        stats[cfg["name"]] = {
            "complete": int(complete), "partial": int(partial), "failed": int(failed),
            "coverage": overall_coverage,
            "mean_question_coverage": statistics.mean(question_coverages) if question_coverages else 0.0,
            "rank": statistics.mean(first_ranks) if first_ranks else 4.0,
            "evidence_found": total_found, "evidence_total": total_expected,
            "chunks": col.count(),
        }
        s = stats[cfg["name"]]
        print(f"[SUMMARY] complete={s['complete']}/8 partial={s['partial']}/8 failed={s['failed']}/8 "
              f"evidence={s['evidence_found']}/{s['evidence_total']} "
              f"coverage={s['coverage']:.1%} mean_question_coverage={s['mean_question_coverage']:.1%}")

    fields = ["question_id", "question", "configuration", "chunk_size_chars", "overlap_chars",
              "expected_evidence", "answer_in_top3", "evidence_rank_order", "evidence_details",
              "top3_pages", "metadata_verified",
              "top1_page", "top1_distance", "top1_source", "top1_chunk_id", "top1_preview",
              "top2_page", "top2_distance", "top2_source", "top2_chunk_id", "top2_preview",
              "top3_page", "top3_distance", "top3_source", "top3_chunk_id", "top3_preview"]
    with CSV_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            details = " | ".join(
                f'{item["anchor"]} [page={item["page"]}, found={item["found"]}, '
                f'rank={item["rank"]}, chunk={item["chunk_id"]}]'
                for item in row["evidence"]
            ) or "ABSENCE_CHECK: source absence is assessed separately"
            out = {
                "question_id": row["qid"], "question": row["question"],
                "configuration": row["config"], "chunk_size_chars": row["size"],
                "overlap_chars": row["overlap"], "expected_evidence": row["expected"],
                "answer_in_top3": row["status"], "evidence_rank_order": row["order"],
                "evidence_details": details, "top3_pages": row["top_pages"],
                "metadata_verified": row["metadata"],
            }
            for i in range(1, 4):
                h = row["hits"][i - 1] if len(row["hits"]) >= i else None
                out[f"top{i}_page"] = h["meta"].get("page_number", "") if h else ""
                out[f"top{i}_distance"] = f'{h["distance"]:.6f}' if h else ""
                out[f"top{i}_source"] = h["meta"].get("source_file", "") if h else ""
                out[f"top{i}_chunk_id"] = h["id"] if h else ""
                out[f"top{i}_preview"] = re.sub(r"\s+", " ", h["doc"])[:220] if h else ""
            writer.writerow(out)

    failures = [r for r in rows if r["status"] in {"NO", "PARTIAL"}]
    if failures:
        worst = min(failures, key=lambda r: (
            sum(item["found"] for item in r["evidence"]) / len(r["evidence"]),
            r["qid"]
        ))
        worst_text = (
            f'أسوأ حالة في نتائج المقارنة: {worst["qid"]} مع {worst["config"]}؛ '
            f'تغطية الأدلة {sum(x["found"] for x in worst["evidence"])}/{len(worst["evidence"])}. '
            f'الأدلة وترتيبها: {worst["order"]}'
        )
    else:
        worst_text = "كل الأسئلة القابلة للإجابة اكتملت في كل الإعدادات."

    winner_name, winner = max(
        stats.items(),
        key=lambda x: (x[1]["coverage"], x[1]["complete"], -x[1]["rank"])
    )
    meta_total = sum(len(r["hits"]) for r in rows)
    meta_valid = sum(
        1 for r in rows for h in r["hits"]
        if h["meta"].get("source_file") == SOURCE
        and isinstance(h["meta"].get("page_number"), int)
        and h["meta"]["page_number"] > 0
    )

    print("\n=== FINAL VERIFICATION ===")
    print(f"Comparison rows: {len(rows)} / 30")
    print(f"Valid source metadata: {meta_valid}/{meta_total}")
    print(f"Best configuration: {winner_name} ({winner['coverage']:.1%} evidence coverage)")
    print(f"Mean question coverage: {winner['mean_question_coverage']:.1%}")
    print(f"Worst case: {worst_text}")
    print("Q9/Q10: ABSENCE_CHECK — لا يتم اعتبار عدم الاسترجاع وحده إثباتًا لغياب المعلومة.")
    print(f"CSV: {CSV_FILE}")
    print("[DONE] راجعي الأدلة ومقتطفات Top 3 قبل اعتماد الاستنتاج النهائي.")

if __name__ == "__main__":
    main()
