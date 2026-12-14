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

Поместите полный экспорт в `artifacts/demo/v1/classification/` и скопируйте эту папку целиком в `artifacts/medical/v1/classification/`, включая дополнительные файлы экспорта. Пример для PowerShell:

~~~powershell
New-Item -ItemType Directory -Force artifacts/medical/v1 | Out-Null
if (-not (Test-Path -LiteralPath 'artifacts/medical/v1/classification')) {
    Copy-Item -LiteralPath 'artifacts/demo/v1/classification' -Destination 'artifacts/medical/v1/classification' -Recurse
}
~~~

Если в Medical уже есть комплект, проверьте его версию перед заменой.

## Воспроизводимость и ограничения

Ноутбуки предназначены для исследования, а рабочее приложение загружает подготовленные корпуса, модели и индексы с диска. MLflow используется для экспериментов и чтения локального экспорта классификации. Для штатного запуска работающий сервер MLflow не требуется.

Медицинские данные и производные артефакты исключены из Git и Docker-образа. Compose подключает рабочие файлы только для чтения. Использование и передача этих материалов требуют соответствующего разрешения. Прототип предназначен для исследовательской работы. Диагностические решения остаются за специалистом.
