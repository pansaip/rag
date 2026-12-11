-- Mock data seed: a small grilled-pork shop ("clients who order grilled pork").
--
-- Follows the same conventions as rag_rw.sql: the values are FIXED (no
-- random(), no now()) so the result is reproducible, and the script is
-- idempotent (drops and recreates the four tables) so re-running resets it.
--
-- Tables (public schema):
--   products      : id (PK), name (unique), unit_price
--   clients       : id (PK), name, email (unique), phone, city,
--                   customer_since, notes
--   orders        : id (PK), client_id (FK -> clients), placed_at,
--                   status (pending/paid/shipped/refunded), total
--   order_items   : id (PK), order_id (FK -> orders), product_id (FK ->
--                   products), quantity, unit_price (price snapshot)
--
-- Shape notes (mirrors the intentional quirks of the users/orders seed):
--   * Client 10 ("Otis Mutton") has NO orders -> INNER vs LEFT JOIN visible.
--   * Client 4 has a pending order (id 5) -> total is not all paid.
--   * Order 8 is refunded, so paid vs gross totals differ.
--
-- Load with any WRITABLE role (NOT the read-only rag_ro used by the MCP
-- server), e.g.:
--   & "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U rag_rw -d rag -w ^
--     -f "C:\Users\ASUS\Documents\rag\pgmcp\grilled_pork_seed.sql"
-- (add -h / -p if not on the local default socket)

BEGIN;

DROP TABLE IF EXISTS public.order_items CASCADE;
DROP TABLE IF EXISTS public.orders      CASCADE;
DROP TABLE IF EXISTS public.clients     CASCADE;
DROP TABLE IF EXISTS public.products    CASCADE;

CREATE TABLE public.products (
    id          integer       PRIMARY KEY,
    name        text          NOT NULL UNIQUE,
    unit_price  numeric(10,2) NOT NULL CHECK (unit_price >= 0)
);

CREATE TABLE public.clients (
    id              integer     PRIMARY KEY,
    name            text        NOT NULL,
    email           text        NOT NULL UNIQUE,
    phone           text,
    city            text,
    customer_since  date        NOT NULL,
    notes           text
);

CREATE TABLE public.orders (
    id         integer       PRIMARY KEY,
    client_id  integer       NOT NULL REFERENCES public.clients (id),
    placed_at  timestamp     NOT NULL,
    status     text          NOT NULL
        CHECK (status IN ('pending', 'paid', 'shipped', 'refunded')),
    total      numeric(10,2) NOT NULL CHECK (total >= 0)
);

CREATE TABLE public.order_items (
    id          integer       PRIMARY KEY,
    order_id    integer       NOT NULL REFERENCES public.orders (id),
    product_id  integer       NOT NULL REFERENCES public.products (id),
    quantity    integer       NOT NULL CHECK (quantity > 0),
    unit_price  numeric(10,2) NOT NULL CHECK (unit_price >= 0)
);

CREATE INDEX orders_client_idx        ON public.orders (client_id);
CREATE INDEX order_items_order_idx    ON public.order_items (order_id);
CREATE INDEX order_items_product_idx  ON public.order_items (product_id);

-- ---------------------------------------------------------------------------
-- Products
-- ---------------------------------------------------------------------------
INSERT INTO public.products (id, name, unit_price) VALUES
    (1, 'Grilled Pork Chop',                12.50),
    (2, 'BBQ Pork Ribs',                     18.00),
    (3, 'Grilled Pork Belly',                14.00),
    (4, 'Pork Satay Skewers',                 6.50),
    (5, 'Char Siu (Cantonese Grilled Pork)',  9.00),
    (6, 'Grilled Pork Shoulder',             11.00),
    (7, 'Grilled Pork Skewers',               7.00),
    (8, 'Pork Belly Bao',                     5.00);

-- ---------------------------------------------------------------------------
-- Clients (10; client 10 has no orders)
-- ---------------------------------------------------------------------------
INSERT INTO public.clients (id, name, email, phone, city, customer_since, notes) VALUES
    ( 1, 'Amara Okafor',    'amara@okafordeli.com',    '+234 803 111 2001', 'Lagos',    '2026-01-05', 'Catering for offices; prefers ribs'),
    ( 2, 'Ben Whitfield',   'ben@whitfieldfeasts.com', '+44 20 7946 0002',  'London',   '2026-01-12', 'Weekend pop-up regular'),
    ( 3, 'Chloe Dubois',    'chloe@maisonpork.fr',     '+33 1 44 55 0003',  'Paris',    '2026-01-19', 'Asks for char siu extra sweet'),
    ( 4, 'Diego Ramírez',   'diego@parrilladiego.mx',  '+52 55 1122 0004',  'Mexico City','2026-02-02', 'Bulk orders; sometimes cancels'),
    ( 5, 'Elif Kaya',       'elif@izmirgrill.tr',      '+90 232 111 0005',  'Izmir',    '2026-02-09', 'Loyalty customer since Feb'),
    ( 6, 'Fiona Gallagher', 'fiona@celticchar.ie',     '+353 1 234 0006',   'Dublin',   '2026-02-16', 'Vegetarian staff, wants fewer satays'),
    ( 7, 'Gordon Ng',       'gordon@ngroast.sg',       '+65 6123 0007',     'Singapore','2026-02-23', 'Delivers to two sites'),
    ( 8, 'Hana Suzuki',     'hana@yakiniku.jp',        '+81 3 1111 0008',   'Tokyo',    '2026-03-02', 'Prefers small skewers'),
    ( 9, 'Ivo Petrov',      'ivo@sofia-smoke.bg',      '+359 2 234 0009',   'Sofia',    '2026-03-09', 'New in March; rising volume'),
    (10, 'Otis Mutton',     'otis@unused.example',     NULL,                'Nowhere',  '2026-03-16', 'Signed up, never ordered yet');

-- ---------------------------------------------------------------------------
-- Orders (18). `total` equals the sum of that order's item line prices.
-- ---------------------------------------------------------------------------
INSERT INTO public.orders (id, client_id, placed_at, status, total) VALUES
    ( 1,  1, '2026-04-02 10:00:00', 'paid',    41.00),
    ( 2,  2, '2026-04-02 12:30:00', 'paid',    32.00),
    ( 3,  1, '2026-04-03 13:15:00', 'shipped', 46.00),
    ( 4,  3, '2026-04-03 15:00:00', 'paid',    37.00),
    ( 5,  4, '2026-04-04 11:20:00', 'pending', 36.00),
    ( 6,  2, '2026-04-05 10:05:00', 'shipped', 28.00),
    ( 7,  5, '2026-04-05 14:45:00', 'paid',    37.50),
    ( 8,  3, '2026-04-06 09:30:00', 'refunded',32.00),
    ( 9,  6, '2026-04-07 12:00:00', 'paid',    28.00),
    (10,  4, '2026-04-08 16:10:00', 'paid',    29.00),
    (11,  7, '2026-04-09 10:50:00', 'shipped', 26.50),
    (12,  5, '2026-04-10 13:25:00', 'paid',    33.00),
    (13,  6, '2026-04-11 11:40:00', 'pending', 28.50),
    (14,  8, '2026-04-12 15:00:00', 'paid',    42.00),
    (15,  7, '2026-04-13 09:15:00', 'paid',    20.00),
    (16,  9, '2026-04-14 12:30:00', 'shipped', 29.50),
    (17,  4, '2026-04-15 14:00:00', 'paid',    30.50),
    (18,  9, '2026-04-16 10:10:00', 'paid',    36.00);

-- ---------------------------------------------------------------------------
-- Order items. (product, qty, price) lines sum to each order's total.
-- ---------------------------------------------------------------------------
INSERT INTO public.order_items (id, order_id, product_id, quantity, unit_price) VALUES
    ( 1,  1, 2, 2, 18.00),  ( 2,  1, 8, 1,  5.00),   -- order 1 = 41.00
    ( 3,  2, 1, 1, 12.50),  ( 4,  2, 4, 3,  6.50),   -- order 2 = 32.00
    ( 5,  3, 3, 2, 14.00),  ( 6,  3, 5, 2,  9.00),   -- order 3 = 46.00
    ( 7,  4, 6, 1, 11.00),  ( 8,  4, 4, 4,  6.50),   -- order 4 = 37.00
    ( 9,  5, 2, 2, 18.00),                               -- order 5 = 36.00
    (10,  6, 5, 1,  9.00), (11,  6, 7, 2,  7.00),
    (12,  6, 8, 1,  5.00),                               -- order 6 = 28.00
    (13,  7, 1, 3, 12.50),                               -- order 7 = 37.50
    (14,  8, 2, 1, 18.00), (15,  8, 3, 1, 14.00),       -- order 8 = 32.00 (refunded)
    (16,  9, 5, 2,  9.00), (17,  9, 8, 2,  5.00),       -- order 9 = 28.00
    (18, 10, 6, 1, 11.00), (19, 10, 2, 1, 18.00),       -- order 10 = 29.00
    (20, 11, 1, 1, 12.50), (21, 11, 7, 2,  7.00),       -- order 11 = 26.50
    (22, 12, 3, 2, 14.00), (23, 12, 8, 1,  5.00),       -- order 12 = 33.00
    (24, 13, 5, 1,  9.00), (25, 13, 4, 3,  6.50),       -- order 13 = 28.50
    (26, 14, 2, 1, 18.00), (27, 14, 7, 2,  7.00),
    (28, 14, 8, 2,  5.00),                               -- order 14 = 42.00
    (29, 15, 6, 1, 11.00), (30, 15, 5, 1,  9.00),       -- order 15 = 20.00
    (31, 16, 4, 3,  6.50), (32, 16, 8, 2,  5.00),       -- order 16 = 29.50
    (33, 17, 1, 1, 12.50), (34, 17, 2, 1, 18.00),       -- order 17 = 30.50
    (35, 18, 2, 2, 18.00);                               -- order 18 = 36.00

-- Refresh planner stats so list_tables row estimates are real, not -1.
ANALYZE public.products;
ANALYZE public.clients;
ANALYZE public.orders;
ANALYZE public.order_items;

COMMIT;
