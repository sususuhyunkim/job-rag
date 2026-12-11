"""
일반 RAG (기술 사전 활용) — IT 채용공고 기술 트렌드 Q&A

구성
  1. 공고 500건을 섹션 단위(업무내용/자격요건/우대사항)로 나눠 청크 생성
  2. 기술 사전으로 공고마다 필수/우대 기술을 뽑아 메타데이터로 저장
  3. 검색 = 임베딩 검색(multilingual-e5-small) + BM25 를 RRF로 합침
     + 질문에서 찾은 회사/직무/기술로 공고를 먼저 걸러냄(사전 필터)
  4. "가장 많이", "순위" 같은 집계형 질문은 메타데이터로 기술 빈도를 계산해 근거로 함께 넣음
  5. LLM(OpenAI 호환 API)이 근거 공고를 인용하며 답변

환경 변수 (.env 또는 셸에서 설정)
  LLM_BASE_URL   예) https://<영주님 서버>/v1
  LLM_API_KEY    (필요 없으면 비워둠)
  LLM_MODEL      예) gpt-6.1-terra
  EMB_BASE_URL   임베딩 API 주소 (OpenAI 호환 /embeddings). 비우면 로컬 sentence-transformers 사용
  EMB_API_KEY
  EMB_MODEL      기본 intfloat/multilingual-e5-small

사용
  python simple_rag.py build                 # 인덱스 만들기 (index/ 폴더에 저장)
  python simple_rag.py ask "백엔드 신입은 어떤 기술을 많이 요구해?"
"""
import os, re, json, math, sys, time, collections
import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "postings_500.jsonl")
DICT_PATH = os.path.join(HERE, "data", "skill_dictionary.csv")
INDEX_DIR = os.path.join(HERE, "index")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-6.1-terra")
EMB_BASE_URL = os.getenv("EMB_BASE_URL", "").rstrip("/")
EMB_API_KEY = os.getenv("EMB_API_KEY", "")
EMB_MODEL = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-small")

SECTIONS = ["업무내용", "자격요건", "우대사항"]


# ---------------------------------------------------------------- 기술 사전
CASE_SENSITIVE = {"Go", "R", "Ray", "Express"}


class SkillDictionary:
    def __init__(self, path=DICT_PATH):
        d = pd.read_csv(path, encoding="utf-8-sig").fillna("")
        self.category = dict(zip(d["skill"], d["category"]))
        entries = []
        for _, r in d.iterrows():
            names = [r["skill"]] + [a.strip() for a in r["aliases"].split(";") if a.strip()]
            for n in names:
                flags = 0 if n in CASE_SENSITIVE else re.IGNORECASE
                pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])(?!-)(?!&)", flags)
                entries.append((len(n), pat, r["skill"]))
        self.entries = sorted(entries, key=lambda x: -x[0])  # 긴 이름부터

    def extract(self, text):
        if not text:
            return set()
        taken = [False] * len(text)
        found = set()
        for _, pat, skill in self.entries:
            for m in pat.finditer(text):
                if any(taken[m.start():m.end()]):
                    continue
                for i in range(m.start(), m.end()):
                    taken[i] = True
                found.add(skill)
        return found


# ---------------------------------------------------------------- 공고 파싱
def parse_doc(text):
    """lightrag_input 형식([공고ID] ... [자격요건] ...)을 필드로 나눔"""
    out = {}
    for key in ["공고ID", "회사", "직무", "경력", "제목", "등록일"]:
        m = re.search(r"\[" + key + r"\]\s*(.*)", text)
        out[key] = m.group(1).strip() if m else ""
    for i, sec in enumerate(SECTIONS):
        nxt = SECTIONS[i + 1] if i + 1 < len(SECTIONS) else None
        pat = r"\[" + sec + r"\]\n(.*?)" + (r"\n\[" + nxt + r"\]" if nxt else r"\Z")
        m = re.search(pat, text, re.S)
        out[sec] = m.group(1).strip() if m else ""
    return out


def load_postings(path=DATA_PATH):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [dict(parse_doc(r["text"]), id=r["id"]) for r in rows]


# ---------------------------------------------------------------- BM25 (한국어: 영어 단어 + 한글 2글자 단위)
def tokenize(text):
    text = text.lower()
    toks = re.findall(r"[a-z][a-z0-9\+\#\.]*", text)
    for word in re.findall(r"[가-힣]+", text):
        toks += [word[i:i + 2] for i in range(len(word) - 1)] or [word]
    return toks


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [collections.Counter(tokenize(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf], dtype=float)
        self.avg = self.len.mean() if len(self.len) else 0
        df = collections.Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        q = tokenize(query)
        s = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            denom_base = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for w in q:
                if w in tf:
                    s[i] += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + denom_base)
        return s


# ---------------------------------------------------------------- 임베딩 (e5는 query:/passage: 접두어 필요)
_local_model = None


def embed(texts, kind="passage", batch=16, pause=0.5):
    texts = [f"{kind}: {t}" for t in texts]
    if EMB_BASE_URL:
        vecs = []
        for i in range(0, len(texts), batch):
            r = requests.post(f"{EMB_BASE_URL}/embeddings",
                              headers={"Authorization": f"Bearer {EMB_API_KEY}"} if EMB_API_KEY else {},
                              json={"model": EMB_MODEL, "input": texts[i:i + batch]}, timeout=120)
            r.raise_for_status()
            vecs += [d["embedding"] for d in sorted(r.json()["data"], key=lambda x: x["index"])]
            if i + batch < len(texts):
                time.sleep(pause)  # 서버 부하를 줄이려고 요청 사이에 쉼
        v = np.array(vecs, dtype=np.float32)
    else:
        global _local_model
        if _local_model is None:
            from sentence_transformers import SentenceTransformer  # pip install sentence-transformers
            _local_model = SentenceTransformer(EMB_MODEL)
        v = _local_model.encode(texts, batch_size=batch, normalize_embeddings=False, show_progress_bar=False)
        v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- 인덱스
def build_index(out_dir=INDEX_DIR):
    sd = SkillDictionary()
    posts = load_postings()
    chunks = []
    for p in posts:
        header = f"[{p['회사']}] {p['제목']} ({p['직무']}, {p['경력']})"
        req, pref = sd.extract(p["자격요건"]), sd.extract(p["우대사항"])
        for sec in SECTIONS:
            if p[sec]:
                chunks.append({"post_id": p["id"], "company": p["회사"], "role": p["직무"],
                               "level": p["경력"], "title": p["제목"], "date": p["등록일"],
                               "section": sec, "text": f"{header}\n[{sec}]\n{p[sec]}",
                               "skills_required": sorted(req), "skills_preferred": sorted(pref)})
    os.makedirs(out_dir, exist_ok=True)
    vecs = embed([c["text"] for c in chunks], "passage")
    np.save(os.path.join(out_dir, "vectors.npy"), vecs)
    with open(os.path.join(out_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"공고 {len(posts)}건 → 청크 {len(chunks)}개 인덱스 저장: {out_dir}")


class Retriever:
    def __init__(self, index_dir=INDEX_DIR):
        self.chunks = [json.loads(l) for l in open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8")]
        self.vecs = np.load(os.path.join(index_dir, "vectors.npy"))
        self.bm25 = BM25([c["text"] for c in self.chunks])
        self.sd = SkillDictionary()
        self.companies = sorted({c["company"] for c in self.chunks}, key=len, reverse=True)
        self.roles = sorted({c["role"] for c in self.chunks if c["role"]}, key=len, reverse=True)

    # 질문에서 회사/직무/기술 찾기 (사전 기반)
    def parse_query(self, q):
        alias = {"배민": "배달의민족", "당근": "당근마켓", "백엔드": "백엔드", "프론트": "프론트엔드"}
        comp = [c for c in self.companies if c in q] or [v for k, v in alias.items() if k in q and v in self.companies]
        role = [r for r in self.roles if r.lower() in q.lower()]
        if not role:
            role = [v for k, v in alias.items() if k in q and v in self.roles]
        return {"companies": comp, "roles": role, "skills": sorted(self.sd.extract(q))}

    def candidate_mask(self, f, use_filter=True, min_docs=5):
        n = len(self.chunks)
        mask = np.ones(n, dtype=bool)
        if not use_filter:
            return mask
        for key, field in [("companies", "company"), ("roles", "role")]:
            if f[key]:
                m = np.array([c[field] in f[key] for c in self.chunks])
                if m.sum() >= min_docs:
                    mask &= m
        if f["skills"]:
            m = np.array([bool(set(f["skills"]) & set(c["skills_required"] + c["skills_preferred"])) for c in self.chunks])
            if (mask & m).sum() >= min_docs:
                mask &= m
        return mask

    def search(self, q, k=8, use_filter=True, mode="hybrid"):
        f = self.parse_query(q)
        mask = self.candidate_mask(f, use_filter)
        idx = np.where(mask)[0]
        ranks = {}
        if mode in ("hybrid", "dense"):
            qv = embed([q], "query")[0]
            dense = self.vecs[idx] @ qv
            for r, i in enumerate(idx[np.argsort(-dense)]):
                ranks[i] = ranks.get(i, 0) + 1 / (60 + r)
        if mode in ("hybrid", "bm25"):
            sp = self.bm25.scores(q)[idx]
            for r, i in enumerate(idx[np.argsort(-sp)]):
                ranks[i] = ranks.get(i, 0) + 1 / (60 + r)
        order = sorted(ranks, key=lambda i: -ranks[i])
        hits, seen = [], set()
        for i in order:  # 같은 공고는 한 번만
            c = self.chunks[i]
            if c["post_id"] in seen:
                continue
            seen.add(c["post_id"])
            hits.append(c)
            if len(hits) >= k:
                break
        return f, mask, hits

    def skill_stats(self, mask, top=10):
        """걸러진 공고들의 기술 빈도 (집계형 질문용)"""
        posts = {}
        for c, m in zip(self.chunks, mask):
            if m:
                posts[c["post_id"]] = c
        req = collections.Counter(s for c in posts.values() for s in c["skills_required"])
        pref = collections.Counter(s for c in posts.values() for s in c["skills_preferred"])
        n = len(posts)
        fmt = lambda cnt: ", ".join(f"{s} {v}건({v / n:.0%})" for s, v in cnt.most_common(top)) if n else "없음"
        return n, fmt(req), fmt(pref)


AGG_WORDS = ["많이", "가장", "순위", "top", "비율", "몇", "자주", "주로", "트렌드", "인기"]

SYSTEM_PROMPT = """당신은 IT 채용공고를 근거로 기술 트렌드 질문에 답하는 도우미입니다.
- 반드시 아래 [근거]에 있는 내용만 사용하고, 없는 내용은 모른다고 답하세요.
- 수치를 말할 때는 [통계]의 숫자를 그대로 쓰세요.
- 답변 끝에 참고한 공고를 [회사] 제목 형식으로 2~3개 적으세요.
- 한국어로 간결하게 답하세요."""


def call_llm(messages):
    if not LLM_BASE_URL:
        raise RuntimeError("LLM_BASE_URL 환경 변수를 설정하세요 (예: https://서버주소/v1)")
    r = requests.post(f"{LLM_BASE_URL}/chat/completions",
                      headers={"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {},
                      json={"model": LLM_MODEL, "messages": messages, "temperature": 0}, timeout=180)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def answer(q, retriever, k=8, use_filter=True, mode="hybrid", return_context=False):
    f, mask, hits = retriever.search(q, k=k, use_filter=use_filter, mode=mode)
    ctx = "\n\n".join(f"<공고 {i + 1}>\n{h['text'][:1500]}" for i, h in enumerate(hits))
    stats = ""
    if use_filter and any(w in q.lower() for w in AGG_WORDS):
        n, req, pref = retriever.skill_stats(mask)
        stats = f"[통계] 조건에 맞는 공고 {n}건\n- 자격요건 기술: {req}\n- 우대사항 기술: {pref}\n\n"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{stats}[근거]\n{ctx}\n\n[질문] {q}"}]
    out = call_llm(msgs)
    if return_context:
        return out, {"filters": f, "hits": hits, "stats": stats}
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build_index()
    elif len(sys.argv) >= 3 and sys.argv[1] == "ask":
        r = Retriever()
        print(answer(" ".join(sys.argv[2:]), r))
    else:
        print(__doc__)
