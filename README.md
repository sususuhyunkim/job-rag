# IT 채용공고 기술 트렌드 Q&A — 일반 RAG (기술 사전 활용)

GraphRAG(LightRAG)와 비교하기 위한 **일반 RAG** 구현입니다. LightRAG에 넣은 것과 같은 개발자 공고 500건을 사용합니다.

## 방법
1. **청크:** 공고 1건을 업무내용 / 자격요건 / 우대사항 섹션으로 나눔 (500건 → 1,456개)
2. **메타데이터:** 기술 사전으로 공고마다 필수·우대 기술을 추출해 저장
3. **검색:** 임베딩 검색(`intfloat/multilingual-e5-small`) + BM25를 RRF로 결합
4. **사전 필터:** 질문에서 회사·직무·기술을 찾아 해당 공고로 먼저 범위를 좁힘
5. **집계:** "가장 많이", "순위" 같은 질문은 걸러진 공고의 기술 빈도를 계산해 근거로 함께 제공
6. **생성:** LLM(OpenAI 호환 API)이 근거 공고를 인용해 답변

## 실행
```bash
pip install -r requirements.txt
cp .env.example .env        # 서버 주소·모델명 입력 후
export $(grep -v '^#' .env | xargs)
python simple_rag.py build  # 인덱스 생성 (index/)
python simple_rag.py ask "토스 백엔드 공고에서 가장 많이 요구하는 언어는?"
streamlit run app.py        # 데모 화면
```

## 파일
- `simple_rag.py`: 인덱스 생성, 검색, 답변 생성
- `app.py`: Streamlit 데모 화면
- `data/postings_500.jsonl`: 공고 500건 (LightRAG 입력과 동일)
- `data/skill_dictionary.csv`: 기술 사전

## 비교 실험용 옵션
`answer(q, retriever, use_filter=False, mode="dense")`처럼 사전 필터와 검색 방식을 끄고 켜서 비교할 수 있습니다.
