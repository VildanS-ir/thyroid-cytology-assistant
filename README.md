# Thyroid Cytology Assistant

Исследовательский прототип для анализа цитологических описаний щитовидной железы. В интерфейсе Streamlit доступны два модуля.

- **Классификация Bethesda** определяет категорию по тексту цитологического описания.
- **Поиск похожих случаев** находит сходные описания методами TF-IDF и Sentence Transformers + FAISS.

## Быстрый запуск

1. Установите Docker с Compose и клонируйте репозиторий.

   ~~~sh
   git clone https://github.com/VildanS-ir/thyroid-cytology-assistant.git
   cd thyroid-cytology-assistant
   ~~~

2. Разместите готовые совместимые файлы в корне проекта по путям из таблицы.

   | Компонент | Demo | Medical |
   | --- | --- | --- |
   | Поисковый комплект | `artifacts/demo/v1/search/`, включая `corpus.csv` | `artifacts/medical/v1/search/` |
   | Медицинский корпус | — | `data/processed/prepared_dataset.csv` |
   | Энкодер Sentence Transformers | `artifacts/shared/encoder/` | `artifacts/shared/encoder/` |
   | Экспорт классификации | `artifacts/demo/v1/classification/` | `artifacts/medical/v1/classification/` |

3. Запустите Demo командой `docker compose up --build -d` или Medical командой `docker compose -f compose.medical.yaml up --build -d`. Откройте [http://localhost:8501](http://localhost:8501).

Готового комплекта достаточно для запуска без обработки Excel, обучения моделей и построения индексов. Для страницы Bethesda нужен экспорт классификации. Поиск доступен независимо от него.

## Структура проекта

| Путь | Назначение |
| --- | --- |
| `app.py`, `src/interface/` | Точка входа Streamlit и страницы приложения |
| `src/common/` | Аннотация, подготовка и версионирование данных |
| `src/search/`, `src/classification/` | Построение и загрузка поисковых индексов, загрузка моделей и предсказание Bethesda |
| `notebooks/search/`, `notebooks/classification/` | Исследовательские ноутбуки с экспериментами по поиску и классификации |
| `data/synthetic/`, `data/raw/`, `data/processed/` | Синтетические примеры, исходные Excel-таблицы и результаты подготовки соответственно |
| `artifacts/` | Локальные поисковые и классификационные комплекты и общий энкодер |
| `Dockerfile`, `.dockerignore`, `compose*.yaml` | Сборка образа и конфигурации запуска |

## Режимы Demo и Medical

**Demo** ищет по синтетическому корпусу из `data/synthetic/thyroid_bethesda_examples.csv`. При подготовке комплекта этот корпус сохраняется как `artifacts/demo/v1/search/corpus.csv`. **Medical** ищет по `data/processed/prepared_dataset.csv`.

TF-IDF и FAISS строятся отдельно для каждого корпуса. Энкодер Sentence Transformers, обученные модели Bethesda и пороги уверенности общие для обоих режимов.

## Запуск приложения

### Docker Compose

Команды выполняются из корня репозитория. Оба режима используют один локальный порт. Перед сменой режима остановите текущий контейнер его командой `down`.

| Действие | Demo | Medical |
| --- | --- | --- |
| Первый запуск со сборкой | `docker compose up --build -d` | `docker compose -f compose.medical.yaml up --build -d` |
| Повторный запуск без сборки | `docker compose up --no-build -d` | `docker compose -f compose.medical.yaml up --no-build -d` |
| Просмотр логов | `docker compose logs --tail 100 app` | `docker compose -f compose.medical.yaml logs --tail 100 app` |
| Остановка | `docker compose down` | `docker compose -f compose.medical.yaml down` |

В Windows с Docker внутри WSL2 откройте PowerShell в корне репозитория и добавьте `wsl --` перед командой, например `wsl -- docker compose up --build -d`.

В Docker подтверждена работа **поиска обоими методами в Demo и Medical**. Проверка классификации отдельно не подтверждена.

### Локальный запуск Streamlit

В активированном окружении Python 3.12 установите зависимости из `requirements.txt`. В PowerShell укажите `demo` или `medical` и запустите приложение.

~~~powershell
$env:SEARCH_SOURCE = 'demo'
$env:ARTIFACT_SOURCE = 'folder'
$env:ARTIFACT_ROOT = "artifacts/$env:SEARCH_SOURCE/v1"
python -m streamlit run app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
~~~

Откройте [http://localhost:8501](http://localhost:8501). Для остановки нажмите `Ctrl+C`.

## Подготовка данных

Этот этап нужен для воспроизведения исследования или обновления медицинского корпуса. Поместите `cytology_data_1.xlsx` и `cytology_data_2.xlsx` в `data/raw/` и из корня проекта выполните:

~~~sh
python -m src.common.prepare_data
~~~

~~~text
Исходные Excel → annotate_dataset.py → annotated_dataset.csv → prepare_dataset.py → prepared_dataset.csv
~~~

`annotate_dataset.py` объединяет таблицы, извлекает категории Bethesda из заключений и помечает дубликаты, признаки утечки целевой метки и случаи для ручной проверки. `prepare_dataset.py` отбирает записи с описанием и одной допустимой категорией, исключает записи с пометками утечки или ручной проверки и оставляет первого представителя каждой группы дубликатов среди прошедших фильтрацию. Слишком короткие описания без распознанных маркеров выгружаются в `short_descriptions_review.csv`.

Результаты сохраняются в `data/processed/`, а копии CSV с хешем SHA-256 в имени — в `data/processed/versions/`. Повторный запуск обновляет текущие CSV и может перезаписать ручные правки в `annotated_dataset.csv`.

## Подготовка поисковых артефактов

Если есть готовый совместимый комплект формата 2, скопируйте его вместе с соответствующим корпусом и папкой энкодера. При самостоятельной сборке скачайте закреплённую ревизию энкодера с Hugging Face и сохраните её локально. Этот шаг нужен только при отсутствии `artifacts/shared/encoder/`.

~~~sh
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42', device='cpu', trust_remote_code=False).save_pretrained('artifacts/shared/encoder', safe_serialization=True)"
~~~

Запустите сборку для нужного режима. Для Medical заранее разместите `prepared_dataset.csv` по пути из таблицы быстрого запуска.

~~~sh
python -m src.search.prepare_artifacts --mode demo
python -m src.search.prepare_artifacts --mode medical
~~~

| Файл в каталоге `search/` | Содержимое |
| --- | --- |
| `tfidf_index.joblib` | Векторизатор и TF-IDF-матрица описаний корпуса |
| `sentence_transformers.faiss` | Индекс FAISS для поиска по эмбеддингам описаний |
| `sentence_transformers.json` | Метаданные индекса, корпуса и энкодера |
| `manifest.json` | Формат комплекта, режим и контрольные суммы |
| `corpus.csv` | Подготовленный синтетический корпус, только для Demo |

Приложение сверяет контрольные суммы файлов, версию корпуса, порядок случаев и соответствие FAISS локальному энкодеру. Сборщик повторно использует совместимый комплект. Если корпус изменился, переместите старую папку `search/` и постройте индексы заново.

## Классификационные артефакты

За классификацию отвечает Савелий. Его экспорт содержит обученные модели и пороги уверенности. Полный каталог `classification/` должен иметь следующую структуру:

~~~text
classification/
├── confidence_thresholds.json
├── export_manifest.json
├── logreg/
│   ├── MLmodel
│   └── model.skops
├── calibrated_logreg/
│   ├── MLmodel
│   └── model.skops
└── calibrated_svm/
    ├── MLmodel
    └── model.skops
~~~

### Экспорт из MLflow на компьютере

Экспортёр берёт `confidence_thresholds.json` из завершённого итогового запуска калибровки, находит три соответствующие модели по `model_run_id`, скачивает исходные каталоги моделей целиком и проверяет их совместимость. Затем он готовит один манифест с SHA-256 и одинаковые физические копии комплекта для Demo и Medical. Он не переобучает и не пересериализует модели.

Из корня проекта в активном окружении Python запустите MLflow и в другом терминале выполните:

~~~sh
python -m src.classification.export_artifacts
~~~

Новый итоговый запуск можно выбрать без изменения исходников:

~~~sh
python -m src.classification.export_artifacts --run-id <SUMMARY_RUN_ID>
~~~

Для обновления комплекта запустите команду с `--force`. Перед заменой остановите приложение.

~~~sh
python -m src.classification.export_artifacts --run-id <SUMMARY_RUN_ID> --force
~~~

Если все выбранные комплекты уже содержат указанный Run ID, экспортёр завершает работу без повторного скачивания. Иначе он один раз скачивает модели из MLflow и устанавливает их во временно подготовленные каталоги. Для замены отличающегося или повреждённого непустого комплекта требуется `--force`. Режим `--mode demo` или `--mode medical` обновляет только выбранный комплект. Полный каталог сохраняется в `artifacts/demo/v1/classification/` и `artifacts/medical/v1/classification/`.

Перед обновлением остановите Streamlit и запускайте экспорт последовательно: параллельные экспорты не блокируются. При обычной ошибке установки экспортёр пытается восстановить прежние каталоги. Если восстановление не удалось, он сохраняет временные каталоги `.classification-stage-*` и сообщает их путь. После принудительного завершения процесса временный каталог также может остаться; проверьте его содержимое и рабочие комплекты перед очисткой.

### Одноразовые операции через Docker

Из корня проекта заранее создайте родительские каталоги. Для контейнеров на Linux передайте UID и GID текущего пользователя, чтобы новые файлы оставались доступными на хосте.

~~~sh
mkdir -p artifacts/demo/v1 artifacts/medical/v1 artifacts/shared
export ARTIFACT_UID="$(id -u)" ARTIFACT_GID="$(id -g)"
~~~

Экспорт классификации запускается отдельно от основного приложения. По умолчанию используется образ `welldone1306/thyroid-cytology-assistant:v1.0`, а адрес MLflow внутри контейнера — `http://host.docker.internal:5000`.

~~~sh
docker compose -f compose.artifacts.yaml run --rm export-classification
docker compose -f compose.artifacts.yaml run --rm export-classification --run-id <SUMMARY_RUN_ID> --force
~~~

Compose подключает только файл экспортёра и родительские каталоги классификации. Если старый образ несовместим с локальным модулем, соберите отдельный локальный тег и передайте его через `APP_IMAGE`.

~~~sh
docker build -t thyroid-cytology-assistant:artifacts-local .
export APP_IMAGE=thyroid-cytology-assistant:artifacts-local
~~~

Если общего энкодера ещё нет, его можно подготовить один раз. После этого сборщики поиска используют существующие команды проекта и не требуют MLflow.

~~~sh
docker compose -f compose.artifacts.yaml run --rm prepare-encoder
docker compose -f compose.artifacts.yaml run --rm prepare-search-demo
docker compose -f compose.artifacts.yaml run --rm prepare-search-medical
~~~

Для подключения контейнера к MLflow на Mac Docker Desktop используйте `host.docker.internal:5000`. Если сервер доступен только на loopback хоста или его артефакты возвращают контейнеру недоступные `file://` URI, выполните экспорт через локальный Python из активного окружения. Служебные команды не запускают Streamlit и завершаются после операции.

После успешной замены классификатора пересоздайте контейнер выбранного режима, не пересобирая образ:

~~~sh
docker compose up -d --no-build --force-recreate app
docker compose -f compose.medical.yaml up -d --no-build --force-recreate app
~~~

## Воспроизводимость и ограничения

Ноутбуки предназначены для исследования, а рабочее приложение загружает подготовленные корпуса, модели и индексы с диска. MLflow используется для экспериментов и чтения локального экспорта классификации. Для штатного запуска работающий сервер MLflow не требуется.

Медицинские данные и производные артефакты исключены из Git и Docker-образа. Compose подключает рабочие файлы только для чтения. Использование и передача этих материалов требуют соответствующего разрешения. Прототип предназначен для исследовательской работы. Диагностические решения остаются за специалистом.
