# База даних (PostgreSQL)

Призначення: зберігати **історію експериментів** — кожен запуск методу
(PCA/SVD/AE/VAE) із його метриками, щоб згодом порівнювати результати між
сеансами.

Схема нормалізована й містить **три таблиці** з двома звʼязками:

```
methods (довідник методів)
    ▲
    │ method_id
experiments  ───── dataset_id ─────►  datasets
(результати запусків)                 (набори даних)
```

- `methods` — довідник із 4 методів (PCA, SVD, Autoencoder, VAE);
- `datasets` — набори даних, на яких проводились експерименти;
- `experiments` — самі запуски: посилаються і на метод, і на набір (дві зовнішні
  ключові звʼязки), зберігають усі метрики.

---

## Порядок виконання

Запускати скрипти **по черзі**. Спочатку створити базу, потім підключитися до
неї та виконати решту.

### Крок 1. Створення бази даних

```sql
CREATE DATABASE dim_reduction
    WITH ENCODING = 'UTF8'
         TEMPLATE = template0;
```

> Після цього **підключіться до бази `dim_reduction`** (у pgAdmin — обрати її
> в дереві; у psql — виконати `\c dim_reduction`) і виконуйте наступні кроки
> вже в ній.

### Крок 2. Довідник методів

```sql
CREATE TABLE methods (
    id       SERIAL PRIMARY KEY,
    code     VARCHAR(20)  NOT NULL UNIQUE,   -- технічний код: PCA, SVD, AE, VAE
    name     VARCHAR(100) NOT NULL,          -- людська назва
    category VARCHAR(20)  NOT NULL           -- 'linear' або 'neural'
);

-- Початкове наповнення довідника.
INSERT INTO methods (code, name, category) VALUES
    ('PCA',         'Метод головних компонент',      'linear'),
    ('SVD',         'Сингулярний розклад',           'linear'),
    ('Autoencoder', 'Автоенкодер',                   'neural'),
    ('VAE',         'Варіаційний автоенкодер',       'neural');
```

### Крок 3. Таблиця наборів даних

```sql
CREATE TABLE datasets (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(100) NOT NULL UNIQUE,  -- напр. 'wine', 'mnist'
    n_samples   INTEGER,
    n_features  INTEGER,
    description TEXT,
    created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
```

### Крок 4. Таблиця експериментів

```sql
CREATE TABLE experiments (
    id                SERIAL PRIMARY KEY,
    dataset_id        INTEGER NOT NULL
                          REFERENCES datasets(id) ON DELETE CASCADE,
    method_id         INTEGER NOT NULL
                          REFERENCES methods(id) ON DELETE RESTRICT,
    n_components      INTEGER NOT NULL,
    scaler            VARCHAR(20),            -- 'standard' / 'minmax'
    mse               DOUBLE PRECISION,
    mae               DOUBLE PRECISION,
    r2                DOUBLE PRECISION,
    trustworthiness   DOUBLE PRECISION,
    compression_ratio DOUBLE PRECISION,
    knn_accuracy      DOUBLE PRECISION,    -- точність KNN на стиснених даних
    elapsed_sec       DOUBLE PRECISION,
    params            JSONB,                  -- гіперпараметри (епохи, lr, beta…)
    created_at        TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Індекси для швидкого фільтрування історії.
CREATE INDEX idx_experiments_dataset ON experiments (dataset_id);
CREATE INDEX idx_experiments_method  ON experiments (method_id);
CREATE INDEX idx_experiments_created ON experiments (created_at DESC);
```

---

## Перевірка та приклади запитів

Переконатися, що таблиці створені:

```sql
\dt
-- або:
SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';
```

Перевірити довідник методів:

```sql
SELECT * FROM methods;
```

Приклад: уся історія з назвами методу та набору (демонструє обидва звʼязки):

```sql
SELECT e.id,
       d.name        AS dataset,
       m.code        AS method,
       e.n_components,
       e.mse,
       e.r2,
       e.trustworthiness,
       e.elapsed_sec,
       e.created_at
FROM experiments e
JOIN datasets d ON d.id = e.dataset_id
JOIN methods  m ON m.id = e.method_id
ORDER BY e.created_at DESC;
```

Приклад: найкращий (за MSE) метод для кожного набору:

```sql
SELECT DISTINCT ON (d.name)
       d.name AS dataset, m.code AS method, e.mse
FROM experiments e
JOIN datasets d ON d.id = e.dataset_id
JOIN methods  m ON m.id = e.method_id
ORDER BY d.name, e.mse ASC;
```

---

## Підключення з програми

Параметри підключення задаються у файлі `.env` у корені проєкту
(зразок — `.env.example`):

```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=dim_reduction
DB_USER=postgres
DB_PASSWORD=ваш_пароль
```

Програмний шар для запису/читання історії додамо наступним кроком
(модуль `core/database.py`) — він підставлятиме ці параметри й вставлятиме
рядки в таблицю `experiments`.

---

## Видалення (якщо знадобиться перестворити)

```sql
DROP TABLE IF EXISTS experiments;
DROP TABLE IF EXISTS datasets;
DROP TABLE IF EXISTS methods;
-- базу цілком: спочатку відключитися від неї, потім
-- DROP DATABASE IF EXISTS dim_reduction;
```
