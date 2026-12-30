-- The live structure before personal_ratings.sql, from an export on 2026-12-29,
-- with made-up ids. The auth and storage parts are small stand-ins for Supabase's.

CREATE ROLE anon NOLOGIN;
CREATE ROLE authenticated NOLOGIN;

CREATE SCHEMA auth;
GRANT USAGE ON SCHEMA auth TO anon, authenticated;
CREATE TABLE auth.users (id uuid PRIMARY KEY, email text);
CREATE FUNCTION auth.jwt() RETURNS jsonb LANGUAGE sql STABLE AS
    $$ SELECT coalesce(nullif(current_setting('request.jwt.claims', true), ''), '{}')::jsonb $$;
CREATE FUNCTION auth.uid() RETURNS uuid LANGUAGE sql STABLE AS
    $$ SELECT (auth.jwt() ->> 'sub')::uuid $$;
CREATE FUNCTION auth.role() RETURNS text LANGUAGE sql STABLE AS
    $$ SELECT auth.jwt() ->> 'role' $$;

CREATE SCHEMA storage;
GRANT USAGE ON SCHEMA storage TO anon, authenticated;
CREATE TABLE storage.buckets (
    id text PRIMARY KEY, name text NOT NULL, public boolean DEFAULT false,
    file_size_limit bigint, allowed_mime_types text[]
);
CREATE TABLE storage.objects (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    bucket_id text REFERENCES storage.buckets (id), name text
);
ALTER TABLE storage.objects ENABLE ROW LEVEL SECURITY;
GRANT ALL ON storage.objects TO anon, authenticated;
CREATE FUNCTION storage.foldername(name text) RETURNS text[] LANGUAGE sql IMMUTABLE AS
    $$ SELECT (string_to_array(name, '/'))[1 : array_length(string_to_array(name, '/'), 1) - 1] $$;

-- Supabase grants everything in public by default and relies on policies.
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON TABLES TO anon, authenticated;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON SEQUENCES TO anon, authenticated;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON FUNCTIONS TO anon, authenticated;

CREATE TABLE public.cellars (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL DEFAULT 'Home cellar',
    created_at timestamptz NOT NULL DEFAULT now(),
    created_by uuid NOT NULL DEFAULT auth.uid()
);
CREATE TABLE public.cellar_members (
    cellar_id uuid NOT NULL REFERENCES public.cellars (id) ON DELETE CASCADE,
    user_id uuid NOT NULL REFERENCES auth.users (id) ON DELETE CASCADE,
    role text NOT NULL DEFAULT 'member',
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (cellar_id, user_id)
);
CREATE TABLE public.wines (
    id serial PRIMARY KEY,
    wine_name text NOT NULL,
    producer text,
    vintage double precision,
    notes text,
    score double precision NOT NULL,
    liked boolean NOT NULL,
    price double precision,
    country text,
    region text,
    wine_color text,
    is_sparkling boolean,
    is_natural boolean,
    sweetness text,
    acidity double precision,
    minerality double precision,
    fruitiness double precision,
    tannin double precision,
    body double precision,
    created_at timestamp DEFAULT CURRENT_TIMESTAMP,
    updated_at timestamp DEFAULT CURRENT_TIMESTAMP,
    user_id uuid NOT NULL DEFAULT auth.uid(),
    added_by text,
    cellar_id uuid REFERENCES public.cellars (id) ON DELETE CASCADE,
    created_by uuid DEFAULT auth.uid(),
    CONSTRAINT unique_user_wine_vintage UNIQUE (user_id, wine_name, vintage)
);
CREATE INDEX idx_liked ON public.wines (liked);
CREATE INDEX idx_user_id ON public.wines (user_id);
CREATE INDEX idx_wine_name ON public.wines (wine_name);

CREATE FUNCTION public.set_wines_added_by() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER AS $$
begin
  new.added_by := auth.jwt() ->> 'email';
  return new;
end;
$$;
CREATE TRIGGER wines_set_added_by BEFORE INSERT ON public.wines
    FOR EACH ROW EXECUTE FUNCTION public.set_wines_added_by();
CREATE FUNCTION public.wines_set_audit_fields() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER AS $$
begin
  if new.created_by is null then new.created_by := auth.uid(); end if;
  if new.added_by is null then new.added_by := auth.jwt() ->> 'email'; end if;
  return new;
end;
$$;
CREATE TRIGGER trg_wines_audit BEFORE INSERT ON public.wines
    FOR EACH ROW EXECUTE FUNCTION public.wines_set_audit_fields();

INSERT INTO auth.users (id, email) VALUES
    ('00000000-0000-0000-0000-00000000000a', 'ana@example.com'),
    ('00000000-0000-0000-0000-00000000000b', 'ben@example.com'),
    ('00000000-0000-0000-0000-00000000000c', 'outsider@example.com');
INSERT INTO public.cellars (id, created_by) VALUES
    ('10000000-0000-0000-0000-000000000000', '00000000-0000-0000-0000-00000000000a');
INSERT INTO public.cellar_members (cellar_id, user_id) VALUES
    ('10000000-0000-0000-0000-000000000000', '00000000-0000-0000-0000-00000000000a'),
    ('10000000-0000-0000-0000-000000000000', '00000000-0000-0000-0000-00000000000b');
INSERT INTO public.wines
    (wine_name, vintage, score, liked, wine_color, sweetness, acidity, user_id, cellar_id)
VALUES
    ('Alpha', 2020, 8, true, 'White', 'Dry', 7,
     '00000000-0000-0000-0000-00000000000a', '10000000-0000-0000-0000-000000000000'),
    ('Beta', 0, 4, false, 'Red', NULL, NULL,
     '00000000-0000-0000-0000-00000000000b', '10000000-0000-0000-0000-000000000000');

ALTER TABLE public.wines ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.cellars ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.cellar_members ENABLE ROW LEVEL SECURITY;
CREATE POLICY anon_read_shared_cellar ON public.wines FOR SELECT TO anon
    USING (cellar_id = '10000000-0000-0000-0000-000000000000');
CREATE POLICY authed_read_shared_cellar ON public.wines FOR SELECT TO authenticated
    USING (cellar_id = '10000000-0000-0000-0000-000000000000');
CREATE POLICY authed_insert_shared_cellar ON public.wines FOR INSERT TO authenticated
    WITH CHECK (cellar_id = '10000000-0000-0000-0000-000000000000');
CREATE POLICY authed_update_shared_cellar ON public.wines FOR UPDATE TO authenticated
    USING (cellar_id = '10000000-0000-0000-0000-000000000000')
    WITH CHECK (cellar_id = '10000000-0000-0000-0000-000000000000');
CREATE POLICY authed_delete_shared_cellar ON public.wines FOR DELETE TO authenticated
    USING (cellar_id = '10000000-0000-0000-0000-000000000000');

INSERT INTO storage.buckets (id, name, public) VALUES
    ('wine-images', 'wine-images', true), ('other', 'other', false);
INSERT INTO storage.objects (bucket_id, name) VALUES
    ('wine-images', 'wines/old.png'), ('wine-images', '1/photo.jpg');
CREATE POLICY "Give anon users access to JPG images in folder 8qmy7w_0" ON storage.objects
    FOR SELECT USING (bucket_id = 'wine-images' AND (storage.foldername(name))[1] = 'wines'
                      AND auth.role() = 'anon');
CREATE POLICY "Give anon users access to JPG images in folder 8qmy7w_3" ON storage.objects
    FOR DELETE USING (bucket_id = 'wine-images' AND (storage.foldername(name))[1] = 'wines'
                      AND auth.role() = 'anon');
CREATE POLICY unrelated_policy ON storage.objects FOR SELECT TO authenticated
    USING (bucket_id = 'other');
