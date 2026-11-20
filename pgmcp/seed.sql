-- Mock data seed for the rag-postgres MCP server (pgmcp/).
--
-- Creates a small, deterministic `users` + `orders` shop in the `public`
-- schema and loads it. Values are fixed (no random(), no now()) so the
-- result is reproducible. The dataset is deliberately shaped to satisfy
-- the end-to-end assertions in pgmcp/smoke_e2e.py:
--
--   * `users`: id (PK), email (unique), full_name, created_at
--   * `orders`: id (PK), user_id (FK -> users), amount, placed_at, status,
--     index `orders_user_idx` on user_id
--   * Ada Lovelace is the UNIQUE top-spender with EXACTLY 2 orders
--     (her two orders are the only ones above 50 -> count(amount > 50) = 2)
--
-- Load with any writable role (NOT the read-only rag_ro), e.g.:
--   docker exec -i <pg> psql -U postgres -d rag < seed.sql
-- or:
--   psql "$PG_DATABASE_URL" -f seed.sql
--
-- It is idempotent: it drops and recreates the two tables, so re-running
-- resets the mock data cleanly.

BEGIN;

DROP TABLE IF EXISTS public.orders CASCADE;
DROP TABLE IF EXISTS public.users CASCADE;

CREATE TABLE public.users (
    id          integer     PRIMARY KEY,
    email       text        NOT NULL UNIQUE,
    full_name   text        NOT NULL,
    created_at  timestamp   NOT NULL
);

CREATE TABLE public.orders (
    id         integer       PRIMARY KEY,
    user_id    integer       NOT NULL REFERENCES public.users (id),
    amount     numeric(10,2) NOT NULL CHECK (amount >= 0),
    placed_at  timestamp     NOT NULL,
    status     text          NOT NULL
        CHECK (status IN ('pending', 'paid', 'shipped', 'refunded'))
);

CREATE INDEX orders_user_idx ON public.orders (user_id);

-- ---------------------------------------------------------------------------
-- Users (13; the last has no orders, to make INNER vs LEFT JOIN visible)
-- ---------------------------------------------------------------------------
INSERT INTO public.users (id, email, full_name, created_at) VALUES
    ( 1, 'ada@analytical.engine',   'Ada Lovelace',      '2026-01-04 09:15:00'),
    ( 2, 'grace@flow.programmer',   'Grace Hopper',      '2026-01-09 11:30:00'),
    ( 3, 'alan@enigma.breaker',     'Alan Turing',       '2026-01-14 08:00:00'),
    ( 4, 'marge@orbit.software',    'Margaret Hamilton', '2026-01-21 14:45:00'),
    ( 5, 'kleene@lambda.calc',      'Stephen Kleene',    '2026-01-28 10:10:00'),
    ( 6, 'barbara@algebraic.design','Barbara Liskov',    '2026-02-03 16:20:00'),
    ( 7, 'john@backus.formula',     'John Backus',       '2026-02-10 09:50:00'),
    ( 8, 'dennis@unix.kith',        'Dennis Ritchie',    '2026-02-17 13:05:00'),
    ( 9, 'bjarne@system.prog',      'Bjarne Stroustrup', '2026-02-24 15:35:00'),
    (10, 'katherine@computing.table','Katherine Johnson','2026-03-03 12:00:00'),
    (11, 'charles@babbage.engine',  'Charles Babbage',   '2026-03-10 07:45:00'),
    (12, 'hedy@frequency.hop',      'Hedy Lamarr',       '2026-03-17 18:30:00'),
    (13, 'edsger@control.struct',   'Edsger Dijkstra',   '2026-03-24 09:00:00');

-- ---------------------------------------------------------------------------
-- Orders (40). Only Ada's two (ids 1, 2) exceed 50 -> count(amount > 50) = 2.
-- Every other amount is <= 50, so no other user's total can approach Ada's.
-- ---------------------------------------------------------------------------
INSERT INTO public.orders (id, user_id, amount, placed_at, status) VALUES
    ( 1,  1, 120.00, '2026-02-01 10:00:00', 'paid'),      -- Ada  ( > 50 )
    ( 2,  1, 240.00, '2026-02-20 15:30:00', 'shipped'),   -- Ada  ( > 50 )
    ( 3,  2,  45.00, '2026-02-02 09:12:00', 'paid'),
    ( 4,  2,  18.50, '2026-02-05 13:40:00', 'shipped'),
    ( 5,  3,  32.00, '2026-02-03 11:00:00', 'paid'),
    ( 6,  3,  40.00, '2026-02-08 16:20:00', 'refunded'),
    ( 7,  4,  12.75, '2026-02-04 10:30:00', 'paid'),
    ( 8,  4,  27.25, '2026-02-09 14:05:00', 'paid'),
    ( 9,  4,  35.00, '2026-02-12 09:55:00', 'shipped'),
    (10,  6,  50.00, '2026-02-06 08:15:00', 'paid'),      -- exactly 50, NOT > 50
    (11,  7,  22.00, '2026-02-07 12:45:00', 'pending'),
    (12,  8,  49.99, '2026-02-10 10:20:00', 'paid'),
    (13,  9,  33.33, '2026-02-11 15:10:00', 'shipped'),
    (14, 10,  25.00, '2026-02-13 11:35:00', 'paid'),
    (15, 10,  20.00, '2026-02-14 16:00:00', 'paid'),
    (16, 11,  15.00, '2026-02-15 09:00:00', 'refunded'),
    (17, 12,  44.00, '2026-02-16 13:25:00', 'paid'),
    (18,  5,   9.99, '2026-02-18 10:50:00', 'pending'),
    (19,  6,  10.00, '2026-02-19 14:30:00', 'paid'),
    (20,  3,  12.00, '2026-02-21 09:00:00', 'paid'),
    (21,  2,  30.00, '2026-02-22 10:15:00', 'shipped'),
    (22,  4,  21.50, '2026-02-23 11:30:00', 'pending'),
    (23,  7,   8.00, '2026-02-24 12:45:00', 'paid'),
    (24,  8,  19.99, '2026-02-25 14:00:00', 'paid'),
    (25,  9,  26.00, '2026-02-26 15:15:00', 'shipped'),
    (26, 10,  14.00, '2026-02-27 16:30:00', 'paid'),
    (27,  5,  42.00, '2026-02-28 10:45:00', 'paid'),
    (28,  6,  33.00, '2026-03-01 11:00:00', 'shipped'),
    (29, 12,  16.75, '2026-03-02 12:15:00', 'pending'),
    (30, 11,  28.00, '2026-03-03 13:30:00', 'paid'),
    (31,  3,   5.50, '2026-03-04 14:45:00', 'refunded'),
    (32,  4,  47.00, '2026-03-05 15:00:00', 'paid'),
    (33,  2,  24.00, '2026-03-06 16:15:00', 'shipped'),
    (34,  8,  31.25, '2026-03-07 09:30:00', 'paid'),
    (35,  9,  11.00, '2026-03-08 10:45:00', 'paid'),
    (36, 10,  39.00, '2026-03-09 11:00:00', 'shipped'),
    (37, 12,   7.50, '2026-03-10 12:15:00', 'paid'),
    (38,  7,  29.00, '2026-03-11 13:30:00', 'pending'),
    (39,  5,  36.00, '2026-03-12 14:45:00', 'paid'),
    (40,  6,  23.00, '2026-03-13 15:00:00', 'shipped');

-- Refresh planner stats so list_tables row estimates are real, not -1.
ANALYZE public.users;
ANALYZE public.orders;

COMMIT;
