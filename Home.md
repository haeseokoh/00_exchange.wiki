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