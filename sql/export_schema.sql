-- Decant - describe the live database. Read-only: it changes nothing.
--
-- Run in the Supabase SQL editor. It returns one cell of JSON with tables,
-- constraints, policies, grants, functions, triggers and photo buckets.
-- It returns no wines, ratings or emails. Policies can contain account or
-- cellar ids, so keep the result out of git.

SELECT jsonb_pretty(jsonb_build_object(
    'columns', (
        SELECT jsonb_agg(jsonb_build_object(
            'table', table_name, 'column', column_name, 'type', udt_name,
            'nullable', is_nullable, 'default', column_default
        ) ORDER BY table_name, ordinal_position)
        FROM information_schema.columns
        WHERE table_schema = 'public'
    ),
    'constraints', (
        SELECT jsonb_agg(jsonb_build_object(
            'table', conrelid::regclass::text, 'name', conname,
            'definition', pg_get_constraintdef(oid)
        ) ORDER BY conrelid::regclass::text, conname)
        FROM pg_constraint
        WHERE connamespace = 'public'::regnamespace AND conrelid <> 0
    ),
    'indexes', (
        SELECT jsonb_agg(indexdef ORDER BY tablename, indexname)
        FROM pg_indexes
        WHERE schemaname = 'public'
    ),
    'row_security', (
        SELECT jsonb_object_agg(relname, relrowsecurity)
        FROM pg_class
        WHERE relnamespace = 'public'::regnamespace AND relkind IN ('r', 'p')
    ),
    'policies', (
        SELECT jsonb_agg(to_jsonb(p) ORDER BY schemaname, tablename, policyname)
        FROM pg_policies p
        WHERE schemaname IN ('public', 'storage')
    ),
    'grants', (
        SELECT jsonb_agg(jsonb_build_object(
            'table', table_name, 'role', grantee, 'can', privilege_type
        ) ORDER BY table_name, grantee, privilege_type)
        FROM information_schema.role_table_grants
        WHERE table_schema = 'public' AND grantee IN ('anon', 'authenticated')
    ),
    'functions', (
        SELECT jsonb_agg(pg_get_functiondef(p.oid) ORDER BY p.proname)
        FROM pg_proc p
        WHERE p.pronamespace = 'public'::regnamespace
          AND p.prokind = 'f'
          AND NOT EXISTS (
              SELECT 1 FROM pg_depend d WHERE d.objid = p.oid AND d.deptype = 'e'
          )
    ),
    'triggers', (
        SELECT jsonb_agg(pg_get_triggerdef(oid) ORDER BY tgname)
        FROM pg_trigger
        WHERE NOT tgisinternal
          AND tgrelid IN (
              SELECT oid FROM pg_class WHERE relnamespace = 'public'::regnamespace
          )
    ),
    'buckets', (
        SELECT jsonb_agg(jsonb_build_object('id', id, 'public', public) ORDER BY id)
        FROM storage.buckets
    ),
    'counts', jsonb_build_object(
        'wines', (SELECT count(*) FROM public.wines),
        'cellars', (SELECT count(*) FROM public.cellars),
        'cellar_members', (SELECT count(*) FROM public.cellar_members),
        'accounts', (SELECT count(*) FROM auth.users)
    )
)) AS decant_schema;
