# W7D6 — مساعد الدعم الفني المعتمد على Docker Knowledge Base

## أنا ببني إيه؟

أنا هنا بتعامل مع موقف شركة عندها فريق دعم فني بيرد على أسئلة متكررة. المطلوب مش Chatbot يجاوب وخلاص؛ المطلوب مساعد يقرأ Knowledge Base محددة، ويرجع إجابة ومعاها مصدر واضح، ولو الدليل مش كفاية يحوّل التذكرة لإنسان بدل ما يخمّن.

اخترت توثيق Docker الرسمي كمصدر عام. المشروع بيجمع بين Chunking وEmbeddings وVector Search وRAG API وقرار Answer / Escalation وn8n Workflow وEvaluation قابل لإعادة التشغيل.

## شكل النظام

```mermaid
flowchart TD
 A[Customer Ticket] --> B[n8n Webhook]
 B --> C[FastAPI RAG]
 C --> D[Chunking + Embeddings]
 D --> E[Chroma Top-K]
 E --> F[Evidence Gate + LLM]
 F --> G{Decision}
 G -->|answered| H[Reply with Answer + Sources]
 G -->|not_found| I[Escalation Log]
 I --> J[Human Support Queue]
 H --> K[Webhook Response]
 J --> L[Escalation Response]
 C -. service/model error .-> M[Safe Failure Response]
 M --> I
```

## التشغيل في 4 خطوات

المتطلبات: Python 3.11+، Ollama، وn8n. الإعداد الافتراضي متوافق مع Ollama على `127.0.0.1:11435`؛ لو السيرفر عندك على منفذ تاني عدّلي `OLLAMA_URL` في `.env`. أول تشغيل يحتاج إنترنت لتنزيل صفحات Docker الرسمية ونموذج التضمين.

1. جهّز البيئة وثبّت المكتبات:
   ```bash
   cd W7D6
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   ```
2. نزّل صفحات Knowledge Base وابنِ الفهرس:
   ```bash
   python build_kb.py
   python index_kb.py
   ```
3. شغّل Ollama بالنموذج المحدد، وبعدها شغّل الـ API:
   ```bash
   OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen2.5:3b
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
4. شغّل n8n على Fedora باستخدام Podman، وبعدها استوردي `n8n_workflow.json` وفعّلي الـ Workflow:
   ```bash
   podman volume create n8n_data
   podman run -it --rm --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
   ```
   افتحي `http://localhost:5678`. عنوان `host.containers.internal` في الـ Workflow بيوصل حاوية n8n بالـ API على جهاز Fedora. لو بتستخدمي Docker بدل Podman غيّريه إلى `host.docker.internal`.

   بعد تفعيل الـ Workflow، افتحي Terminal تانية وشغّلي التقييم:
   ```bash
   python evaluate.py
   ```

## الـ API

### POST /api/v1/answer

طلب تجريبي:

```json
{
  "ticket_id": "T-1001",
  "question": "What is the difference between a Docker image and a container?"
}
```

استجابة الإجابة المدعومة:

```json
{
  "ticket_id": "T-1001",
  "status": "answered",
  "answer": "…",
  "sources": [{"title": "02_containers", "url": "https://docs.docker.com/..."}]
}
```

لو الدليل مش كفاية، الحالة `not_found` والإجابة بتكون null. لو الـ API أو Ollama وقع، الخدمة بترجع HTTP 503 برسالة آمنة؛ الـ Workflow لازم يحوّل الحالة دي للبشر بدل ما يسيب العميل من غير رد.

### POST /api/v1/escalations

بيسجل التذكرة في `data/escalations.jsonl` بحالة `pending_human_review`. الملف محلي ومش بيتحط في Git.

## n8n Workflow

الـ Workflow بيستقبل Webhook، ويبعت السؤال للـ API، وبعدها يفرّع حسب `status`:
- `answered`: يرجع الإجابة وروابط المصادر للعميل.
- `not_found`: يسجل التذكرة في Escalation Log ويرجع رسالة إن موظف الدعم هيراجعها.
- خطأ اتصال أو فشل API: يحوّل التذكرة برسالة آمنة، من غير ما يعرض تفاصيل داخلية أو Stack Trace.

استيراد ملف `n8n_workflow.json` هو نقطة البداية؛ راجعي عنوان الـ API وبيانات اعتماد الـ Webhook بعد الاستيراد حسب طريقة تشغيل n8n عندك.

## التقييم

مجموعة الأسئلة في `golden_dataset.json` فيها 20 سؤال بنفس التوزيع المطلوب: 8 مباشرة، 4 متفرقة، 4 غامضة، و4 خارج نطاق الإجابة. سكربت `evaluate.py` بيشغّل Baseline Top-3 وبعده Top-5 كتجربة تحسين، وبيولد:
- `results/evaluation_results.csv`
- `results/evaluation_summary.json`

الأرقام مش هتتكتب يدويًا في README. بعد التشغيل، انقلي القيم الناتجة من ملف الملخص هنا، وسجلي هل Top-5 حسّن قرار الإجابة ولا زوّد False Answers أو زمن الاستجابة. السكربت كمان بيطلع أسوأ 3 حالات حسب صحة القرار وتغطية المصطلحات المرجعية.

### جدول النتائج الفعلية

| المقياس | Baseline Top-3 | Improved Top-5 |
|---|---:|---:|
| Decision accuracy | Pending execution | Pending execution |
| Answerable recall | Pending execution | Pending execution |
| Correct abstention rate | Pending execution | Pending execution |\n| False answer rate | Pending execution | Pending execution |
| Mean answer term coverage | Pending execution | Pending execution |
| Mean latency | Pending execution | Pending execution |

مقياس Answer term coverage مجرد تطابق كلمات مرجعية، مش حكم دلالي كامل على صحة الإجابة. لا يوجد رقم تجريبي معتمد قبل تشغيل السكربت على البيئة الفعلية.

## فيديو العرض (3–5 دقائق)\n\nجهزت سيناريو العرض في [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md). الفيديو النهائي ورابطه بيتضافوا بعد تسجيل التشغيل الحقيقي؛ مفيش فيديو متسجل أو رابط مرفق حاليًا.\n\n## حدود النظام

- الـ Knowledge Base بتغطي صفحات Docker المختارة فقط، مش كل توثيق Docker.
- أسئلة الأعطال محتاجة تفاصيل زي logs ونسخة Docker ونظام التشغيل؛ السؤال العام بيتحوّل بدل تشخيص تخميني.
- قرار الامتناع الحالي بيعتمد على حد مسافة استرجاع وقرار النموذج؛ لازم نراجع معايرته على مجموعة الأسئلة والاختبارات المفاجئة.
- الـ LLM ممكن يخطئ في تفسير دليل صحيح؛ وجود مصدر لا يثبت صحة كل جملة في الإجابة.
- سجل التحويل الحالي ملف JSONL محلي، مش نظام تذاكر مؤسسي متعدد المستخدمين.
- مفيش Authentication أو Rate Limiting أو PII redaction في نسخة التقييم الحالية؛ ماينفعش تتعرض مباشرة للإنترنت أو تستقبل بيانات عملاء حقيقية.
- صفحات التوثيق بتتغير؛ ملف Manifest بيسجل الروابط وبصمات المحتوى وقت التنزيل.

## هيكل الملفات

```text
W7D6/
├── app.py
├── build_kb.py
├── evaluate.py
├── golden_dataset.json
├── n8n_workflow.json
├── requirements.txt
├── .env.example
├── README.md
├── knowledge_base/       # generated official-doc snapshots
├── chroma_db/            # generated vector index
├── data/                 # local escalation log
├── tests/                # delivery contract tests\n└── results/              # generated evaluation output
```
