# Thyroid Cytology Assistant

Исследовательский прототип Streamlit для классификации Bethesda и поиска похожих цитологических случаев. Поиск индексирует только поле `description`. Bethesda и заключение показываются в карточках найденных случаев. После подготовки поиск работает с локальными индексами TF‑IDF и Sentence Transformers + FAISS. Исследовательские ноутбуки и эксперименты MLflow ведутся отдельно.

## Окружение

Рабочая цель — CPython 3.12 на Linux x86_64 или Windows x64. Для Docker требуется Docker Engine 28 или новее либо Docker Desktop с таким Engine, Compose v2 и поддержкой Linux-контейнеров. Образ использует Debian Bookworm, CPython 3.12.16 и CPU-колёса пакетов.

| Файл | Назначение |
| --- | --- |
| `requirements-runtime.txt` | Streamlit, поиск и существующий загрузчик Bethesda. Включает пакет MLflow для локального экспорта. |
| `requirements-prepare.txt` | Те же версии и openpyxl для подготовки корпуса из Excel. |
| `requirements-linux-cpu.lock` | Ограничения версий для Linux x86_64. Используются при сборке Docker. |
| `requirements.txt` | Исследования и разработка, включая текущие зависимости ноутбуков и pytest. |

**Статус проверки.** В отдельной копии проекта на Ubuntu WSL2 выполнен `docker compose config` для Demo и Medical. Пробная сборка с `COPY .` подтвердила, что файлы-маркеры данных, артефактов, ноутбуков, окружения и секретов исключены из build context. Приёмка образов, поиска и тестов на синтетике продолжается. Медицинские данные и реальный экспорт Bethesda в эту проверку не входят.

## Demo через Docker Compose

1. В корне клона создайте выходные каталоги от своего пользователя. Пустой каталог `classification/` позволяет подключить том без экспорта Bethesda.

   ```bash
   mkdir -p artifacts/demo/v1/search/deployment artifacts/demo/v1/classification artifacts/shared/encoder
   ```

   В PowerShell используйте:

   ```powershell
   New-Item -ItemType Directory -Force artifacts/demo/v1/search/deployment, artifacts/demo/v1/classification, artifacts/shared/encoder
   ```

   На Linux с UID или GID, отличным от 1000, задайте `THYROID_UID` и `THYROID_GID` равными своим `id -u` и `id -g`. Сервису подготовки нужна запись в каталоги поиска и энкодера.

2. Проверьте конфигурацию и соберите оба образа.

   ```bash
   docker compose config --quiet
   docker compose --profile prepare build
   ```

3. Если локальный энкодер ещё отсутствует, подготовьте его на машине с разрешённым доступом к Hugging Face или подключите готовый проверенный комплект. Эта команда скачивает только публичные файлы закреплённого энкодера.

   ```bash
   docker compose run --rm prepare-search --encoder-only --allow-download
   ```

4. Соберите индексы из `data/synthetic/thyroid_bethesda_examples.csv`, запустите приложение и отдельно проверьте готовность поиска.

   ```bash
   docker compose run --rm prepare-search
   docker compose up -d app
   docker compose exec -T app python -m src.search.prepare_artifacts --mode demo --check
   ```

Откройте `http://127.0.0.1:8501` и выберите **Поиск похожих случаев**. HTTP-healthcheck проверяет ответ Streamlit, а флаг `--check` проверяет корпус, оба индекса и локальный энкодер. `prepare-search` включается через профиль `prepare` или при явном вызове. Сервис `app` запускается независимо.

Для готового комплекта разместите `current.json` вместе с соответствующей папкой `builds/` в каталоге `DEMO_SEARCH_DIR` и подключите общий энкодер. Когда образ уже собран, достаточно `docker compose up -d app`. По умолчанию Compose использует `artifacts/demo/v1/search/deployment/` на хосте. Это отдельный каталог внутри `search/`, чтобы старые Demo-индексы и TF‑IDF с историческим словарём оставались вне контейнера.

## Medical через Docker Compose

Работайте с медицинским корпусом только после отдельно согласованной технической изоляции и с разрешёнными локальными файлами. Medical использует самостоятельный `compose.medical.yaml`. Для него явно укажите подготовленный CSV. Для предварительного построения CSV из master или Excel используйте локальный CLI из следующего раздела.

Пример PowerShell:

```powershell
$env:MEDICAL_CORPUS_FILE = 'D:\authorized\prepared_dataset.csv'
New-Item -ItemType Directory -Force artifacts/medical/v1/search, artifacts/medical/v1/classification, artifacts/demo/v1/classification, artifacts/shared/encoder

docker compose -f compose.medical.yaml config --quiet
docker compose -f compose.medical.yaml --profile prepare build
docker compose -f compose.medical.yaml run --rm prepare-search
docker compose -f compose.medical.yaml up -d app
docker compose -f compose.medical.yaml exec -T app python -m src.search.prepare_artifacts --mode medical --check
```

В Bash задайте путь через `export MEDICAL_CORPUS_FILE=/path/to/authorized/prepared_dataset.csv` и создайте те же каталоги через `mkdir -p`. Для Medical нужен заранее подготовленный общий энкодер. Сервис подготовки работает с `network_mode: none`. Приложение получает только готовый CSV, рабочие индексы, энкодер и комплект Bethesda в режиме чтения. Классификационный экспорт из Demo подключается только к медицинскому сервису подготовки.

Сервис `app` использует bridge-сеть с публикацией порта на localhost и офлайн-загрузкой моделей. Ограничение исходящего трафика приложения на уровне сети проверяется на целевом хосте при согласовании изоляции.

Если Medical и Demo запускаются одновременно, задайте одному из проектов другой `STREAMLIT_PORT` и используйте его в браузере.

## Запуск без Docker

В новом окружении Python 3.12 установите подготовительные зависимости. Для запуска с готовыми индексами и энкодером достаточно `requirements-runtime.txt`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip --isolated install --only-binary=:all: -r requirements-prepare.txt
.\.venv\Scripts\python.exe -m pip check
```

В Linux используйте `python3.12 -m venv .venv`, затем `.venv/bin/python`. Для установки укажите `-c requirements-linux-cpu.lock` вместе с выбранным файлом зависимостей. В следующих примерах `python` означает интерпретатор этого окружения.

```bash
python -m src.search.prepare_artifacts --encoder-only --allow-download
python -m src.search.prepare_artifacts --mode demo
python -m src.search.prepare_artifacts --mode demo --check
```

Для запуска общего приложения с локальной классификацией:

```powershell
$env:SEARCH_SOURCE = 'demo'
$env:ARTIFACT_SOURCE = 'folder'
$env:ARTIFACT_ROOT = Join-Path $PWD.Path 'artifacts/demo/v1'
python -m streamlit run app.py --server.address=127.0.0.1
```

Для Medical выберите один вход:

```bash
python -m src.search.prepare_artifacts --mode medical --medical-corpus "/path/to/prepared.csv"
python -m src.search.prepare_artifacts --mode medical --medical-annotated "/path/to/annotated.csv"
python -m src.search.prepare_artifacts --mode medical --medical-raw "/path/to/table1.xlsx" "/path/to/table2.xlsx"
```

Из master или двух Excel CLI создаёт версию корпуса `prepared_<sha256>.csv` в `data/processed/search_corpora/` или в заданном `SEARCH_PREPARED_ROOT`. Правила отбора описаны в [подготовке датасета](docs/dataset_preparation.md). Готовый CSV читается по явно переданному пути. При повторном запуске CLI сверяет фактические входы, в том числе если подготовленный файл уже существует. CSV, созданный из master или Excel, можно указать в `MEDICAL_CORPUS_FILE` для Compose.

Для локального Medical установите `SEARCH_SOURCE=medical`, `ARTIFACT_SOURCE=folder` и `ARTIFACT_ROOT=artifacts/medical/v1`. При сборке из внешнего подготовленного CSV задайте `SEARCH_CORPUS_PATH` на этот же файл. Для автоматически сформированного корпуса приложение использует записанное в манифесте имя и `SEARCH_PREPARED_ROOT`. Запустите Streamlit той же командой, что в Demo.

## Подготовка и повторная сборка

По умолчанию CLI подготавливает оба метода. `--mode all` требует явного медицинского источника и проверенного локального энкодера.

```bash
python -m src.search.prepare_artifacts --mode demo --method tfidf
python -m src.search.prepare_artifacts --mode demo --method sentence_transformers
python -m src.search.prepare_artifacts --mode demo --force
python -m src.search.prepare_artifacts --mode all --medical-corpus "/path/to/prepared.csv"
```

При повторной подготовке CLI переиспользует проверенный индекс, соответствующий корпусу и настройкам метода. `--force` пересобирает выбранные методы. При изменении корпуса оба старых индекса теряют совместимость с новым порядком случаев. Если изменились только настройки одного метода, второй индекс можно переиспользовать. TF‑IDF можно подготовить без энкодера.

Рабочая раскладка локального CLI:

```text
artifacts/
  demo/v1/
    classification/
    search/
      current.json
      builds/<build-id>/
        manifest.json
        corpus.csv
        tfidf_index.joblib
        sentence_transformers.faiss
        sentence_transformers.json
  medical/v1/
    classification/
    search/
      current.json
      builds/<build-id>/
        manifest.json
        tfidf_index.joblib
        sentence_transformers.faiss
        sentence_transformers.json
  shared/encoder/
    <revision>/manifest.json
    <revision>/model/
```

Манифест хранит порядок случаев, настройки методов, версии библиотек и SHA‑256. Текущая сборка выбирается одним указателем `current.json`, предыдущие сборки можно хранить для отката. Индексы исследовательских ноутбуков остаются в своих каталогах. Подключайте только артефакты из доверенного источника. SHA‑256 помогает обнаружить повреждение файлов, а доверие к манифесту зависит от его источника. Для FAISS согласуйте значимые версии зависимостей между подготовкой и runtime. Для Docker проще собрать индексы в парном образе `prepare-search`.

Энкодер — `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` на ревизии `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. Перед публикацией CLI сверяет файлы со снимком Hugging Face. Рабочий процесс загружает общий комплект с диска на CPU. Поиск не запускает сборку при запросе.

## Комплект классификации Bethesda

Для работы страницы Bethesda в обоих режимах нужен доверенный полный экспорт от Савелия. Ожидается исходная структура `artifacts/demo/v1/classification/` с `confidence_thresholds.json`, `export_manifest.json` и каталогами моделей с `MLmodel` и `model.skops`. Дополнительные файлы экспорта сохраняются при копировании. Если каталог классификации отсутствует, Compose может создать пустой каталог для подключения. Страница Bethesda показывает диагностику, а поиск остаётся доступным.

Medical при подготовке проверяет источник и заполняет `artifacts/medical/v1/classification/`. Идентичная копия переиспользуется. Для обновления остановите приложение, выполните синхронизацию и создайте контейнер приложения заново, чтобы загрузчик взял новые модели и пороги.

```bash
docker compose -f compose.medical.yaml stop app
docker compose -f compose.medical.yaml run --rm prepare-search --mode medical --medical-corpus /app/data/medical/prepared_dataset.csv --sync-classification
docker compose -f compose.medical.yaml up -d --force-recreate app
```

Для локального запуска добавьте `--sync-classification` к команде подготовки Medical. Копирование сохраняет предыдущую копию в `.classification-backups/` рядом с каталогом классификации. Обучение и калибровка моделей Bethesda относятся к отдельному процессу Савелия. Один и тот же готовый экспорт в двух режимах может быть производным медицинских данных и используется локально.

Для прежнего исследовательского сценария доступно `ARTIFACT_SOURCE=mlflow`. Классификация тогда читает артефакты локального сервера `http://127.0.0.1:5000`. При необходимости итоговый запуск задаётся через `CLASSIFICATION_SUMMARY_RUN_ID`. Рабочий поиск использует собственные локальные файлы и в этом режиме.

## Переменные окружения

| Переменная | Назначение |
| --- | --- |
| `SEARCH_SOURCE` | `demo` по умолчанию или `medical`. |
| `SEARCH_ARTIFACT_ROOT` | Каталог поиска активного режима с `current.json`. |
| `SEARCH_CORPUS_PATH` | Явный путь к подготовленному медицинскому CSV в приложении и режиме `--check`. |
| `SEARCH_PREPARED_ROOT` | Каталог версий корпуса, созданных из master или Excel. |
| `SEARCH_ENCODER_ROOT` | Общий каталог энкодера, содержащий подпапку закреплённой ревизии. |
| `ARTIFACT_SOURCE`, `ARTIFACT_ROOT` | Режим классификации и каталог с подпапкой `classification/`. В Compose используется `folder`. |
| `DEMO_SEARCH_DIR`, `MEDICAL_ARTIFACT_DIR` | Каталоги хоста для рабочих артефактов Compose. Для Medical укажите родительскую папку `search/` и `classification/`. |
| `THYROID_ENCODER_DIR`, `THYROID_CLASSIFICATION_SOURCE` | Каталоги хоста для общего энкодера и исходного экспорта Bethesda для копирования в Medical. |
| `MEDICAL_CORPUS_FILE` | Явно выбранный подготовленный CSV на хосте. Обязателен для медицинского Compose. |
| `THYROID_UID`, `THYROID_GID`, `STREAMLIT_PORT` | Пользователь контейнера и порт localhost. По умолчанию 1000, 1000 и 8501. |

## Диагностика

| Симптом | Действие |
| --- | --- |
| Нет готового комплекта или одного метода | Запустите подготовку для нужного режима и метода. Для Medical явно укажите вход. |
| Корпус, порядок случаев или SHA‑256 расходятся | Проверьте подключённые CSV и манифест. Пересоберите комплект по нужной версии корпуса или подключите совместимые файлы. |
| Энкодер отсутствует, повреждён или имеет другую ревизию | Подключите проверенную копию или подготовьте закреплённый снимок в чистом каталоге. |
| HTTP отвечает, но поиск недоступен | Выполните `--check` внутри контейнера. Проверьте наличие индексов, энкодера и соответствие версий. |
| Compose сообщает, что путь тома отсутствует | Создайте нужные выходные каталоги и проверьте заданные входные пути. |
| Подготовка сообщает о существующей блокировке | Проверьте, не работает ли другой сборщик. После подтверждённого аварийного прерывания можно убрать оставшийся файл блокировки этого каталога. |
| Bethesda не загружается | Проверьте `ARTIFACT_ROOT`, целостность экспорта Савелия и требования моделей к локальным зависимостям. |

## Приёмка на синтетических данных

После проверки изоляции выполните `python -m pytest tests/search tests/classification` в подготовленном окружении с pytest. Интеграционный тест энкодера включается переменной `THYROID_TEST_ENCODER_ROOT`, указывающей на разрешённый локальный комплект. Для обычной проверки оставьте `RUN_MLFLOW_INTEGRATION` выключенной. Этот режим существующих тестов требует отдельного согласования.

Проверьте оба файла Compose через `config`, запустите Demo с нуля и повторите подготовку. Проверьте доступность localhost, оба метода поиска и работу поиска без экспорта классификации. Для сценария Medical используйте подготовленный синтетический CSV. Для проверки build context используйте отдельную копию проекта с пустыми файлами-маркерами вместо медицинских данных, секретов и артефактов. Убедитесь, что BuildKit не копирует эти маркеры даже с `COPY .`. Проверку реального медицинского корпуса и полной классификации выполняйте отдельно.
