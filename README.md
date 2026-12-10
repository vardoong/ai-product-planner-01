# AI Product Planner

## 로컬 Ollama 연결 확인

Python 3.12와 Ollama를 설치한 후 프로젝트 루트에서 실행합니다.
Ollama 앱을 열거나 별도 터미널에서 `ollama serve`를 실행합니다.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install ollama==0.6.5 pydantic==2.14.4 pytest==9.2.0
ollama --version
ollama pull qwen3:4b
ollama list
curl --fail --silent --show-error http://127.0.0.1:11434/api/tags
ollama run qwen3:4b '서비스 기획서의 목적을 한국어 한 문장으로 설명해 줘.'
.venv/bin/python scripts/check_ollama.py
```

확인 환경은 Python 3.12.16, Ollama 0.40.21, 모델 `qwen3:4b`입니다.
SDK에서 아래 한국어 응답을 받았습니다.

> 서비스 기획서의 목적은 고객의 니즈를 파악하고, 서비스의 범위와 실행 방안을 명확히하여 효과적으로 서비스를 제공할 수 있도록 하는 것입니다.

스크립트 종료 코드 `1`은 서버 연결 실패, `2`는 모델 미설치,
`3`은 SDK 요청 타임아웃을 뜻합니다.

## 가상 예약 정책 도구 확인

```sh
PYTHONPATH=src .venv/bin/python -m product_planner --answer --trace \
  '이용자가 예약을 취소할 때 적용되는 환불 조건을 정책 ID와 버전을 인용해 알려줘. 환불 처리 기간도 알려줘.'
.venv/bin/python -m pytest -q
```

`--trace`는 검색 및 본문 조회 결과를 표준 오류에 표시합니다.
정책 두 건은 도구 호출을 확인하기 위한 가상 데이터입니다.

## 에이전트 실행 상태 확인

```sh
PYTHONPATH=src .venv/bin/python -m product_planner --answer --json \
  '이용자가 예약을 취소할 때 적용되는 환불 조건과 처리 기간을 알려줘.'
```

JSON에는 종료 이유(`reason`), 확보한 정책 근거(`evidence`), 도구 결과와 오류(`events`),
모델·도구 호출 횟수가 담깁니다. 한도 초과나 모델 오류로 종료하면 기본 CLI에서도
이 정보를 JSON으로 출력하고 종료 코드 1을 반환합니다.

한 실행은 모델 호출 6회, 도구 요청 8회, 전체 180초를 허용합니다.
같은 인자의 조회 결과는 해당 실행에서 재사용하며, 재사용 요청도 도구 요청 횟수에
포함합니다. 두 번 연속으로 정책 근거가 추가되거나 보강되지 않으면 종료합니다.

## 환불 안내 PRD 생성

```sh
PYTHONPATH=src .venv/bin/python -m product_planner \
  '이용자가 예약을 취소할 때 환불 안내를 개선해 줘. 환불 처리 기간도 확인해 줘.'
PYTHONPATH=src .venv/bin/python -m product_planner --json \
  '이용자가 예약을 취소할 때 환불 안내를 개선해 줘. 환불 처리 기간도 확인해 줘.' > refund-run.json
```

기본 출력은 Markdown입니다. JSON의 `planner_result`에는 검증된 PRD 또는 확인 질문이 담깁니다.
정책 ID, 버전, 발췌문 위치와 원문 일치 여부, 요구사항과 수용 기준의 연결을 검증합니다.
검증 실패 시 남은 모델 호출 예산으로 한 번 교정하며, 실패한 응답은 `planner_result`에 담지 않습니다.
정책에 환불 처리 기간이 없으면 해당 기간은 확인 질문으로 남깁니다.
기간을 확정 요구사항이나 수용 기준에 넣으려면 이를 뒷받침하는 정책 문장을 인용해야 합니다.
일반 정책 질의에는 `--answer`를 사용합니다.

## PostgreSQL, API, 워커

프로젝트 루트에서 PostgreSQL을 시작하고 호스트의 Python 환경에 앱을 설치합니다.

```sh
docker compose up -d --wait postgres
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m product_planner.worker --migrate
```

Ollama가 실행 중인 상태에서 아래 명령을 각기 다른 터미널에서 실행합니다.

```sh
.venv/bin/python -m uvicorn product_planner.api:app --host 127.0.0.1 --no-access-log
.venv/bin/python -m product_planner.worker
```

```sh
curl --fail-with-body -H 'Content-Type: application/json' \
  -d '{"request":"이용자가 예약을 취소할 때 환불 조건 안내를 개선해 줘."}' \
  http://127.0.0.1:8000/runs
curl --fail-with-body "http://127.0.0.1:8000/runs/${RUN_ID}"
```

두 번째 명령을 실행하기 전에 첫 응답의 `id`를 `RUN_ID`에 설정합니다.
조회 응답의 `drafts`에는 초안과 정책 출처가 버전별로 들어 있습니다.
`POST /runs/{id}/drafts`에 현재 `base_version`과 수정된 `result`를 보내면 새 버전을 추가합니다.
동시에 같은 버전을 수정하면 한 요청만 성공하고 나머지는 HTTP 409를 받습니다.

워커는 만료된 작업을 가져와 커밋된 모델·도구 결과를 재생합니다. 커밋 전에 중단된 외부 호출은
다시 실행될 수 있습니다. 모델 호출 횟수는 재생해 복원하고 180초 한도는 워커 시도마다 적용합니다.
`--once`로 대기 작업 한 건을 처리할 수 있습니다. Compose의 기본 DB 주소는
`postgresql://planner:planner@127.0.0.1:55432/planner`이며 `PLANNER_DATABASE_URL`로 변경할 수 있습니다.

PostgreSQL 통합 테스트를 포함하려면 아래처럼 실행합니다. 테스트는 고유한 임시 스키마를 사용합니다.

```sh
PLANNER_TEST_DATABASE_URL=postgresql://planner:planner@127.0.0.1:55432/planner \
  .venv/bin/python -m pytest -q
```

## Markdown 정책 검색

Compose의 pgvector 이미지는 기존 PostgreSQL 17 볼륨을 사용합니다.
Ollama가 실행 중인 상태에서 정책을 색인합니다.

```sh
docker compose up -d --wait postgres
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:4b-instruct
.venv/bin/python -m product_planner.index_policies policies
.venv/bin/python -m product_planner --rag --trace \
  '이용자가 예약을 취소할 때 환불 조건 안내를 개선해 줘.'
```

새 API 작업은 기본으로 색인된 정책을 사용합니다. CLI에서는 `--rag`로 같은 경로를 선택합니다.
검색 프로젝트와 모델은 실행 환경의 `PLANNER_POLICY_PROJECT`와 `PLANNER_EMBEDDING_MODEL`로
설정하며, 기본값은 각각 `reservations`와 `qwen3-embedding:0.6b`입니다.
API 요청 본문과 모델 도구 인자로는 검색 프로젝트를 바꿀 수 없습니다.

정책 문서는 TOML 헤더와 Markdown 본문으로 구성됩니다. 예시는 [이용자 환불 정책](policies/customer-refund.md)을
참조하세요. `valid_from`은 포함, `valid_until`은 제외이며 `retired = true`는 조회 대상에서 제외합니다.
검색과 본문 조회에 동일한 적용 기간과 프로젝트 조건을 사용합니다.
Markdown 인용에는 색인 디렉터리 기준 파일 경로와 줄 번호가 표시됩니다.
예약 환불 정책에는 `cancellation_actor`를 지정합니다. 취소 주체에 맞는 정책만 초안에
전달하며, 두 주체를 비교하는 요청에는 두 정책을 모두 인용해야 합니다. 취소 주체나 적용
정책을 확인할 수 없으면 질문을 반환합니다. 메타데이터를 수정한 뒤에는 색인을 다시 만듭니다.

검색은 정확한 정책 ID를 우선하고, 나머지는 코사인 유사도 0.45 이상을 최대 5개까지 반환합니다.
다른 모델은 `index_policies --model MODEL policies`로 별도 색인을 만들고 평가한 뒤
`PLANNER_EMBEDDING_MODEL`을 변경합니다. 같은 모델로 다시 색인하면 해당 모델의 색인 전체를
한 트랜잭션에서 교체합니다.

## 초안 검토 및 승인

API와 워커를 시작하기 전에 같은 검토자 이름과 토큰을 두 프로세스에 설정합니다.
`PLANNER_REVIEWER`의 기본 이름은 `local-reviewer`입니다.

```sh
export PLANNER_REVIEW_TOKEN="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
.venv/bin/python -m product_planner.worker --migrate
```

토큰을 설정한 환경에서 API와 워커를 시작한 뒤 브라우저에서
[로컬 검토 화면](http://127.0.0.1:8000/review)을 엽니다. 완료된 실행 ID, 최신 초안 버전,
가짜 어댑터와 실행 대상을 입력합니다. 화면에서 작업 종류와 실제로 전달될 제목·본문,
내용 해시 및 만료 시각을 확인한 뒤 승인하거나 반려할 수 있습니다.
승인 요청은 15분간 유효하며, 초안을 수정하면 새 버전으로 검토를 요청합니다.

승인과 실행 대기열 등록은 같은 DB 트랜잭션에서 처리됩니다. 워커는 실행 직전에
현재 검토자 권한, 최신 초안 버전, 작업·대상·내용 해시, 만료를 확인합니다.
가짜 Notion·GitHub 전달 결과는 PostgreSQL에 저장됩니다. 같은 실행 키로 재시도해도 전달
레코드는 한 건만 생성됩니다. 전달 여부를 확인할 수 없으면 `review_required`로 표시됩니다.

검토 화면은 아래 API에 Bearer 토큰을 사용합니다.

| 요청 | 동작 |
| --- | --- |
| `POST /runs/{id}/approvals` | `draft_version`, `adapter`, `target`으로 전달 내용 미리보기 생성 |
| `GET /approvals/{id}` | 승인 상태와 실행 결과 조회 |
| `POST /approvals/{id}/decision` | `decision`(`approved` 또는 `rejected`)과 화면에 표시된 `content_hash`로 결정 제출 |

## 평가와 CI

[평가 기준과 로컬 실행 방법](evaluation/README.md)에 한국어 요청 20건, 검색 10건,
사람 검토 5건의 합격 기준을 정리했습니다. [GitHub Actions](.github/workflows/tests.yml)는
Ollama 없이 PostgreSQL과 테스트 대역으로 전체 pytest를 실행합니다.

RAG의 기본 생성 모델은 `qwen3:4b-instruct`입니다. 생성 모델은 `PLANNER_MODEL`로
지정할 수 있습니다. API는 요청을 등록할 때 모델 태그를
저장하므로, 등록 후 워커를 다시 시작해도 해당 요청은 같은 모델을 사용합니다.
