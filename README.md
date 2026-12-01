# FTEC5660 Homework 4: Retrieval for a RAG Research Assistant

This repository implements the retrieval half of an equity-research RAG assistant. The generator is supplied by the starter. This code prepares the evidence it sees.

## Setup and public test

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw4.py --data-folder public_test
```

The runner writes `results.csv`. Use `python check_offline.py` to check Task 1.1 and Task 1.2 without an API key. Use `python run_ablation.py` to reproduce the variant runs in `evaluation/`.

The local `.env` routes `make_llm()` through OpenCode Go account 2 with `deepseek-v4.1-flash`, `DEEPSEEK_API_BASE` and `x-opencode-session`. The saved `results.csv` is the 75/75 public run from that route. Grading uses its own key and the original `deepseek-v4-flash` model through `make_llm()`.

## Homework 4 solution

### Pipeline

```mermaid
flowchart LR
    A[HTML document] --> B[BeautifulSoup block parser]
    B --> C[table_to_text<br/>caption + row label + column headers]
    C --> D[Section-aware chunks<br/>at most 1500 characters]
    D --> E[Metadata<br/>source, company, fiscal year, doc type]
    E --> F[BM25 index<br/>numbers and light plural normalisation]
    G[Question] --> H[parse_query<br/>companies, year, doc type]
    H --> I[Entity and year support check]
    F --> J[Candidate pool<br/>metadata filter + term overlap boost]
    I --> J
    J --> K[Per-company allocation<br/>for comparisons]
    K --> L[LLM answerability check<br/>and reranking]
    L --> M[At most 5 chunks]
    M --> N[Fixed DeepSeek generator]
```

The parser walks headings, paragraphs, list items and tables in document order. `table_to_text` places every value on one line with its row label, column header and caption, so a number keeps its meaning when the generator reads it. Each chunk carries the four required metadata fields plus its section and chunk kind. Chunks stay below 1500 characters while keeping all sampled probes.

`parse_query` returns the companies, the named fiscal year and the document type. It uses the allowed DeepSeek model for company extraction and a deterministic parser for the year and doc type. A regex fallback keeps the parser working during an API error. The index uses BM25 over lexical tokens, with numbers, plural forms and question terms treated carefully. Retrieval filters by company, doc type and plausible document years. It allocates separate slots to each company in a comparison. A final LLM pass checks whether the candidate passages contain the requested fact and selects up to five passages. Questions about unknown companies, unsupported years, or undisclosed figures return an empty list, so the generator answers `NOT FOUND`.

### Ablation study

Each variant changes one component relative to the row above it. All numbers come from the public test set and the saved CSV files in `evaluation/`.

| Variant | Change added | Recall@5 | Kept | Rejected | Accuracy | Est. points | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | Naive `get_text()` chunks, whole-corpus BM25, no query logic | 71.7% | 100.0% | 0.0% | 75.0% | 53.15 | 6.1s |
| V1 | Structured table text and section-aware chunks | 91.3% | 100.0% | 0.0% | 85.0% | 62.00 | 7.5s |
| V2 | Query parsing plus company, year and doc-type filtering | 91.3% | 100.0% | 71.4% | 95.0% | 71.14 | 6.7s |
| V3 | Separate retrieval slots for each company in a comparison | 95.7% | 100.0% | 71.4% | 96.7% | 71.48 | 7.6s |
| V4 / final | Answerability check, LLM reranking and term-overlap boost | 100.0% | 100.0% | 100.0% | 100.0% | 75.00 | 46.1s |

Structured table text raises recall from 71.7% to 91.3% because each value reaches the index with its row and column labels. Metadata filtering lifts accuracy to 95.0% and rejects 71.4% of unanswerable questions by catching unknown companies and unsupported years. Per-company allocation completes both sides of comparison questions and lifts comparison recall to 100%. The final answerability check removes the remaining undisclosed-figure questions and reranking brings the correct table row into the five-chunk context. The extra LLM calls raise runtime from under eight seconds to about 46 seconds, well inside the 30-minute limit.

### Error analysis

An early full run scored 71.97/75. The query parser matched the letters `rating` inside `operating income`, so several annual-report questions were routed to research reports. Word-boundary matching restored the intended document type and recovered those questions. One inventory question ranked the correct balance-sheet chunk seventh. A question-term overlap boost and the final reranker placed that chunk inside the selected five.

The final public run scores 100% on table parsing, chunk validation, query parsing, retrieval validity, recall@5, abstention and answer accuracy. The controlled `evaluation/final.csv` run took 46.1 seconds with roughly 120k retrieval tokens and 34k generator tokens. The local OpenCode Go rerun that produced `results.csv` took 148.2 seconds with the same 75/75 score. The private corpus uses the same document structure and question proportions, and the design transfers through parsed metadata and question structure.

## Homework 4 Reflection

**Feifan Xia | 1155204948**

### The person I want to become

I want to become an independent researcher who notices questions before they become datasets. AI can make surprising connections and uncover patterns I would miss. Its strength begins with information that has already been captured. I want to work where knowledge lives in practice, place, relationship and unwritten context: a researcher's taste, a craftsman's feel, local trust, an athlete's body awareness and a community's memory.

That ambition sits beside a second goal: to remain physically alive in the world. I want a mind that can form original questions and a body that can run, lift, play and recover. A full life gives me more ways to observe reality and more material to think with.

### Which ambitions still matter

My ambition to work on large-model and agent systems still matters. I want to build tools that help analysts, engineers and students reason with real evidence. This homework sharpened that interest because it showed how much of an answer's quality comes from the information pipeline around the model. A clean generator over weak evidence gives a weak result. A careful pipeline gives the model a fair chance.

I also want to become a serious amateur athlete. Fitness gives me a form of knowledge that a language model can discuss and never perform. The training plan can be generated. The strength, coordination, discipline and joy come from my own repetitions.

### What I want to be known for

I want to be known for judgment, honesty, care for detail and a vivid physical life. Productivity will be common. A person who notices the wrong year in a table, asks for the missing source and explains an uncertainty clearly will stay valuable. So will a person who can play a good game, hike a long trail, cook for friends and show up with energy.

This matters especially in finance. A confident number can move a decision. The habits behind a trustworthy research assistant, such as checking the company, the fiscal year and the unit, are the same habits behind a trustworthy analyst. I want those habits to be visible in my work.

### What I am willing to struggle for

I will keep reading primary sources and learning the domain behind the data. An agent can summarize a report quickly. I still want to understand how the report was built, which accounting line connects to a business decision and what a number leaves out. That understanding takes time, and I want to keep paying that cost.

I will also struggle for direct human communication. Professional life will move toward polished AI-generated messages and, increasingly, agent-to-agent exchange. In friendship, family, love and community, I want every important message to pass through my own voice. I want to keep the hesitation, repair, presence and responsibility that make communication mine.

### What remains valuable

Problem framing will remain valuable. The person who turns a vague question into a clear retrieval target will get better work from any agent. Evaluation design will remain valuable because progress depends on knowing which component helped. Domain knowledge will remain valuable because it tells us which source counts as evidence.

Taste will remain valuable. AI can produce many competent options. Taste chooses what matters, what fits the situation and what deserves to become a decision. Taste comes from experience, attention and a personal hierarchy of values. Care, patience and accountability will matter as much as technical skill.

### How I will define myself

I define myself through the standards I choose, the people I love and the commitments I keep. Achievement gives one signal of value, and it gives a thin picture of a person.

> "In its reality it is the ensemble of the social relations."
>
> Karl Marx, *Theses on Feuerbach*, VI

This quote gives me the clearest answer to the question "what is a person?" I become myself through family, friends, teachers, collaborators and the communities I serve. My identity lives in those relations and in the responsibility I accept within them.

### What I will start tomorrow

I will train consistently, improve at a sport and protect time for pleasure, friendship and rest. A longer, healthier life gives me a better chance to witness the world after the singularity and take part in the long transition toward communism.

I will also keep a short evidence log for important decisions: the claim, the source, the assumption and the strongest contrary signal. I will ask "what would change my mind" before I commit to an answer. I will spend part of each day working on a hard problem and forming my own view, then use an agent to challenge and improve that view. These habits turn powerful agents into partners in judgment.
