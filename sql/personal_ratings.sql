-- Decant - ratings in their own table, members-only access, private photos.
--
-- Run once in the Supabase SQL editor, before deploying the app version that
-- reads `tastings`. Everything runs in one transaction: if any part fails,
-- nothing changes. docs/DATABASE.md has the run order and the way back.

BEGIN;

-- Stop early if the database is not the one this was written for.
DO $$
BEGIN
    IF to_regclass('public.tastings') IS NOT NULL THEN
        RAISE EXCEPTION 'public.tastings exists. This migration has already run.';
    END IF;
    IF EXISTS (
        SELECT 1 FROM public.wines w
        WHERE NOT EXISTS (
            SELECT 1 FROM public.cellar_members m
            WHERE m.cellar_id = w.cellar_id AND m.user_id = w.user_id
        )
    ) THEN
        RAISE EXCEPTION 'Some wines were added by an account that is not a cellar member. Add it to cellar_members first.';
    END IF;
END $$;


-- 1. Backup. The API does not expose the private schema.
CREATE SCHEMA IF NOT EXISTS private;
CREATE TABLE private.wines_before_tastings AS TABLE public.wines;
ALTER TABLE private.wines_before_tastings ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON private.wines_before_tastings FROM PUBLIC, anon, authenticated;


-- 2. One place that decides who belongs to a cellar.
CREATE FUNCTION private.is_cellar_member(target_cellar uuid)
RETURNS boolean
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
    SELECT EXISTS (
        SELECT 1 FROM public.cellar_members m
        WHERE m.cellar_id = target_cellar AND m.user_id = (SELECT auth.uid())
    )
$$;
REVOKE ALL ON FUNCTION private.is_cellar_member(uuid) FROM PUBLIC;
GRANT USAGE ON SCHEMA private TO authenticated;
GRANT EXECUTE ON FUNCTION private.is_cellar_member(uuid) TO authenticated;


-- 3. Ratings. One row is one tasting of one wine. The members of a cellar share
--    its ratings, and the newest one counts.
CREATE TABLE public.tastings (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    wine_id integer NOT NULL REFERENCES public.wines (id) ON DELETE CASCADE,
    -- Who typed it in. The rating stays when that account is deleted.
    rater_id uuid DEFAULT auth.uid() REFERENCES auth.users (id) ON DELETE SET NULL,
    -- Empty when nobody entered a date.
    tasted_on date,
    score double precision NOT NULL CHECK (score BETWEEN 1 AND 10),
    liked boolean NOT NULL,
    tags text[] NOT NULL DEFAULT '{}' CHECK (cardinality(tags) <= 10),
    -- "Better than your last similar bottle?" points at the rating of that
    -- bottle. A second link to `wines` would break the app's cellar query,
    -- because the API could no longer tell which link to follow.
    comparison text CHECK (comparison IN ('better', 'same', 'worse')),
    compared_to bigint REFERENCES public.tastings (id) ON DELETE SET NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT tastings_comparison_complete CHECK (
        compared_to IS NULL OR (compared_to <> id AND comparison IS NOT NULL)
    )
);
CREATE INDEX tastings_wine ON public.tastings (wine_id);

-- The scores you already gave. Same time as `bought_at` below, so none of these
-- wines waits for a new rating.
INSERT INTO public.tastings (wine_id, rater_id, score, liked, created_at)
SELECT id, user_id, score, liked, coalesce(created_at AT TIME ZONE 'UTC', now())
FROM public.wines
WHERE score IS NOT NULL AND liked IS NOT NULL;

-- A comparison may only point at a rating in a cellar you belong to. A policy
-- cannot read its own table, so this function does.
CREATE FUNCTION private.can_see_tasting(target bigint)
RETURNS boolean
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
    SELECT EXISTS (
        SELECT 1
        FROM public.tastings t
        JOIN public.wines w ON w.id = t.wine_id
        WHERE t.id = target AND private.is_cellar_member(w.cellar_id)
    )
$$;
REVOKE ALL ON FUNCTION private.can_see_tasting(bigint) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION private.can_see_tasting(bigint) TO authenticated;


-- 4. Limits on wines. An unknown value is NULL, never 0.
-- The old rating columns stay until the new app has replaced this one, but
-- nobody can write to them (see the grants below).
UPDATE public.wines SET vintage = NULL WHERE vintage = 0;

ALTER TABLE public.wines
    ALTER COLUMN score DROP NOT NULL,
    ALTER COLUMN liked DROP NOT NULL,
    ALTER COLUMN cellar_id SET NOT NULL,
    ADD COLUMN photo_path text,
    ADD COLUMN grape text,
    -- Shared by the cellar. Buying again moves `bought_at` forward, so a wine
    -- waits for a rating while `bought_at` is later than its last one.
    -- A wine that is only saved must be added with `bought_at` NULL. The default
    -- is for the current app, which only adds wines you have.
    ADD COLUMN saved_at timestamptz,
    ADD COLUMN bought_at timestamptz DEFAULT now(),
    ADD CONSTRAINT wines_text_length CHECK (
        length(wine_name) BETWEEN 1 AND 300
        AND length(producer) <= 300
        AND length(region) <= 300
        AND length(country) <= 300
        AND length(grape) <= 300
        AND length(notes) <= 10000
    ),
    ADD CONSTRAINT wines_vintage_range CHECK (vintage BETWEEN 1800 AND 2100),
    ADD CONSTRAINT wines_price_range CHECK (price BETWEEN 0 AND 100000),
    ADD CONSTRAINT wines_color_known CHECK (
        wine_color IN ('White', 'Red', 'Rosé', 'Orange')
    ),
    ADD CONSTRAINT wines_sweetness_known CHECK (
        sweetness IN ('Dry', 'Medium-Dry', 'Medium-Sweet', 'Sweet')
    ),
    ADD CONSTRAINT wines_features_range CHECK (
        acidity BETWEEN 1 AND 10
        AND minerality BETWEEN 1 AND 10
        AND fruitiness BETWEEN 1 AND 10
        AND tannin BETWEEN 1 AND 10
        AND body BETWEEN 1 AND 10
    ),
    ADD CONSTRAINT wines_photo_in_own_folder CHECK (
        photo_path LIKE id::text || '/%'
    ),
    DROP CONSTRAINT unique_user_wine_vintage;

-- Every wine from before counts as bought when it was added.
UPDATE public.wines SET bought_at = coalesce(created_at AT TIME ZONE 'UTC', now());

-- One entry per wine in the cellar, whoever added it. A plain unique constraint
-- would let a wine with no vintage in twice.
CREATE UNIQUE INDEX unique_cellar_wine_vintage
    ON public.wines (cellar_id, wine_name, coalesce(vintage, 0));


-- 5. Access. Policies are combined with OR, so every old one has to go.
DO $$
DECLARE
    old_policy record;
BEGIN
    FOR old_policy IN
        SELECT schemaname, tablename, policyname
        FROM pg_policies
        WHERE (schemaname = 'public'
               AND tablename IN ('wines', 'cellars', 'cellar_members', 'tastings'))
           OR (schemaname = 'storage' AND tablename = 'objects'
               AND concat(qual, with_check) LIKE '%wine-images%')
    LOOP
        EXECUTE format('DROP POLICY %I ON %I.%I',
            old_policy.policyname, old_policy.schemaname, old_policy.tablename);
    END LOOP;
END $$;

ALTER TABLE public.wines ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.cellars ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.cellar_members ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.tastings ENABLE ROW LEVEL SECURITY;

-- Start from nothing, then grant what the app uses. Guests get nothing, and
-- nobody can edit membership or ownership through the API.
REVOKE ALL ON public.wines, public.cellars, public.cellar_members, public.tastings
    FROM anon, authenticated;
GRANT SELECT ON public.wines, public.cellars, public.cellar_members, public.tastings
    TO authenticated;

GRANT INSERT (
    cellar_id, wine_name, producer, vintage, notes, price, country, region,
    wine_color, is_sparkling, is_natural, sweetness,
    acidity, minerality, fruitiness, tannin, body,
    grape, saved_at, bought_at
) ON public.wines TO authenticated;
GRANT UPDATE (
    wine_name, producer, vintage, notes, price, country, region,
    wine_color, is_sparkling, is_natural, sweetness, photo_path,
    grape, saved_at, bought_at
) ON public.wines TO authenticated;
GRANT USAGE ON SEQUENCE public.wines_id_seq TO authenticated;

GRANT INSERT (wine_id, tasted_on, score, liked, tags, comparison, compared_to)
    ON public.tastings TO authenticated;
GRANT UPDATE (tasted_on, score, liked, tags, comparison, compared_to), DELETE
    ON public.tastings TO authenticated;

CREATE POLICY members_read_cellar ON public.cellars
    FOR SELECT TO authenticated USING (private.is_cellar_member(id));
CREATE POLICY members_read_members ON public.cellar_members
    FOR SELECT TO authenticated USING (private.is_cellar_member(cellar_id));

CREATE POLICY members_read_wines ON public.wines
    FOR SELECT TO authenticated USING (private.is_cellar_member(cellar_id));
CREATE POLICY members_add_wines ON public.wines
    FOR INSERT TO authenticated WITH CHECK (private.is_cellar_member(cellar_id));
CREATE POLICY members_edit_wines ON public.wines
    FOR UPDATE TO authenticated
    USING (private.is_cellar_member(cellar_id))
    WITH CHECK (private.is_cellar_member(cellar_id));

-- These look the wine up in `wines`, whose own policy hides other cellars.
CREATE POLICY members_read_tastings ON public.tastings
    FOR SELECT TO authenticated
    USING (EXISTS (SELECT 1 FROM public.wines w WHERE w.id = wine_id));
CREATE POLICY members_add_tastings ON public.tastings
    FOR INSERT TO authenticated
    WITH CHECK (
        EXISTS (SELECT 1 FROM public.wines w WHERE w.id = wine_id)
        AND (compared_to IS NULL OR private.can_see_tasting(compared_to))
    );
CREATE POLICY members_edit_tastings ON public.tastings
    FOR UPDATE TO authenticated
    USING (EXISTS (SELECT 1 FROM public.wines w WHERE w.id = wine_id))
    WITH CHECK (
        EXISTS (SELECT 1 FROM public.wines w WHERE w.id = wine_id)
        AND (compared_to IS NULL OR private.can_see_tasting(compared_to))
    );
CREATE POLICY members_remove_tastings ON public.tastings
    FOR DELETE TO authenticated
    USING (EXISTS (SELECT 1 FROM public.wines w WHERE w.id = wine_id));


-- 6. Photos. Private bucket, one folder per wine: <wine id>/<random name>.jpg
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES ('wine-images', 'wine-images', false, 5242880, ARRAY['image/jpeg'])
ON CONFLICT (id) DO UPDATE
SET public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

CREATE POLICY members_read_wine_photos ON storage.objects
    FOR SELECT TO authenticated
    USING (bucket_id = 'wine-images' AND EXISTS (
        SELECT 1 FROM public.wines w
        WHERE w.id::text = (storage.foldername(objects.name))[1]
    ));
CREATE POLICY members_add_wine_photos ON storage.objects
    FOR INSERT TO authenticated
    WITH CHECK (bucket_id = 'wine-images' AND EXISTS (
        SELECT 1 FROM public.wines w
        WHERE w.id::text = (storage.foldername(objects.name))[1]
    ));
CREATE POLICY members_delete_wine_photos ON storage.objects
    FOR DELETE TO authenticated
    USING (bucket_id = 'wine-images' AND EXISTS (
        SELECT 1 FROM public.wines w
        WHERE w.id::text = (storage.foldername(objects.name))[1]
    ));


-- 7. AI lookups cost money, so each member gets 50 a day. The lookup function
--    calls this with the member's own sign-in before it calls OpenAI.
CREATE TABLE private.lookups (
    user_id uuid NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,
    day date NOT NULL,
    used integer NOT NULL,
    PRIMARY KEY (user_id, day)
);
ALTER TABLE private.lookups ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON private.lookups FROM PUBLIC, anon, authenticated;

CREATE FUNCTION public.use_lookup()
RETURNS boolean
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = ''
AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM public.cellar_members m WHERE m.user_id = auth.uid()
    ) THEN
        RAISE EXCEPTION 'Not a cellar member' USING ERRCODE = '42501';
    END IF;
    -- One statement, so two lookups at the same moment cannot share a place.
    INSERT INTO private.lookups AS l (user_id, day, used)
    VALUES (auth.uid(), (now() AT TIME ZONE 'UTC')::date, 1)
    ON CONFLICT (user_id, day) DO UPDATE SET used = l.used + 1 WHERE l.used < 50;
    RETURN FOUND;
END
$$;
-- Supabase lets everyone run a new function, so take that away by name.
REVOKE ALL ON FUNCTION public.use_lookup() FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.use_lookup() TO authenticated;

COMMIT;

-- Check: both counts must be equal, and `leftover_policies` must be 0.
SELECT
    (SELECT count(*) FROM private.wines_before_tastings) AS wines_before,
    (SELECT count(*) FROM public.tastings) AS ratings_copied,
    (SELECT count(*) FROM pg_policies
     WHERE policyname LIKE '%shared_cellar' OR policyname LIKE 'Give anon%'
    ) AS leftover_policies;
