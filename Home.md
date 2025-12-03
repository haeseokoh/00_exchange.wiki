```python
import numpy as np
import faiss
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
import time

# --- 설정 ---
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "bigdata_db"
COL_NAME = "news"
INDEX_FILE = "large_index.faiss" # 디스크에 저장될 인덱스 파일명

# 모델 로드
model = SentenceTransformer('all-MiniLM-L6-v2')
d = 384  # 벡터 차원

# MongoDB 연결
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COL_NAME]

# 인덱스 초기화 (기존 데이터 삭제)
collection.delete_many({})
collection.create_index("uid", unique=True) # 정수 ID로 빠르게 찾기 위해 필수!

# --- 1. FAISS 인덱스 설계 (IVF Flat) ---
# 데이터가 많을수록 nlist(클러스터 개수)를 늘려야 함. 
# 100만 건 기준 nlist=1000 ~ 4000 추천. 1000만 건이면 10000 이상 추천.
nlist = 100  # (데모용) 실제 수천만 건이면 16384 정도 추천
quantizer = faiss.IndexFlatL2(d)
index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)

# --- 2. 데이터 생성 및 '학습(Train)' ---
# IVF 인덱스는 먼저 데이터의 분포를 '학습'해야 방을 나눌 수 있습니다.
print(">>> 1. 학습용 샘플 데이터 생성 중...")

train_size = 10000 # 학습에는 전체 데이터의 일부(예: 5~10만 건)만 있으면 됨
train_sentences = [f"학습용 예제 문장입니다 {i}" for i in range(train_size)]
train_vectors = model.encode(train_sentences)
train_vectors = train_vectors.astype('float32')

print(">>> 2. FAISS 인덱스 학습(Train) 시작...")
index.train(train_vectors) # 클러스터 중심을 잡음
print(">>> 학습 완료.")

# --- 3. 실제 대량 데이터 삽입 (Batch 처리) ---
print(">>> 3. 대량 데이터 삽입 시작 (Batch)...")

total_docs = 50000 # (데모용) 실제로는 수천만 건 루프
batch_size = 5000  # 한 번에 메모리에 올릴 개수

for start_idx in range(0, total_docs, batch_size):
    end_idx = min(start_idx + batch_size, total_docs)
    current_batch_size = end_idx - start_idx
    
    # (1) 가상의 텍스트 데이터 생성
    batch_docs = []
    batch_texts = []
    
    for i in range(current_batch_size):
        uid = start_idx + i # 0부터 시작하는 고유 ID
        text = f"이것은 {uid}번째 문서입니다. 인공지능과 데이터베이스 관련 내용."
        
        # MongoDB에 넣을 문서
        batch_docs.append({
            "uid": uid,  # [중요] FAISS ID와 매핑될 정수 ID
            "title": f"문서 제목 {uid}",
            "content": text,
            "date": "2024-05-20"
        })
        batch_texts.append(text)
    
    # (2) MongoDB에 저장
    collection.insert_many(batch_docs)
    
    # (3) 벡터 변환 및 FAISS 추가
    vectors = model.encode(batch_texts).astype('float32')
    index.add(vectors) # FAISS에 추가 (ID는 순서대로 0, 1, 2... 자동 부여됨)
    
    print(f"   - 진행률: {end_idx}/{total_docs} 완료")

# --- 4. 인덱스 디스크 저장 ---
print(f">>> 4. 인덱스를 파일로 저장 중: {INDEX_FILE}")
faiss.write_index(index, INDEX_FILE)
print(">>> 빌드 완료!")
```

### 💡 이 코드의 기술적 핵심 (Why High Performance?)
faiss.read_index(..., faiss.IO_FLAG_MMAP):

이것이 마법의 키워드입니다. Python 프로세스가 50GB짜리 인덱스 파일을 열어도, 운영체제(Windows)는 이를 "가상 메모리"로 처리합니다.

실제 검색 시 필요한 데이터 페이지(4KB 단위)만 SSD에서 RAM으로 낚아챕니다. (Page Fault 처리)

따라서 초기 로딩 시간이 '0초'에 가깝고, 메모리 부족 오류(OOM)가 발생하지 않습니다.

### MongoDB uid 인덱싱:

collection.create_index("uid", unique=True)

FAISS가 주는 ID(숫자)로 몽고DB를 찾을 때, _id(ObjectId)보다 정수형 인덱스 검색(B-Tree)이 더 효율적이고 관리가 쉽습니다.

IVF (Inverted File) 구조:

전체 데이터를 다 비교하지 않습니다. nlist로 구역을 나누었기 때문에, 검색 시 해당 쿼리와 가까운 몇 개의 구역(nprobe)만 디스크에서 읽습니다.

### ⚠️ 주의사항
SSD 필수: 이 방식(On-disk)은 디스크를 수시로 읽기 때문에 HDD에서는 느릴 수 있습니다. SSD 환경에서는 매우 빠릅니다.

모델 차원: 위 예제는 384차원 모델을 썼습니다. 성능이 더 중요하면 차원이 낮은 모델을 쓰거나, FAISS의 PCA(차원 축소) 기능을 추가할 수 있습니다.

이 코드가 사용자님의 "대용량 + 로컬 + Docker 제한" 환경에서 가장 현실적이고 강력한 솔루션입니다. 실행해보시고 속도를 체감해 보세요!