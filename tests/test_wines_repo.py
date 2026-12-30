"""Tests for decant.wines_repo.

The Supabase client is mocked. We're testing the function's contract - field filtering, the query filters, and what it returns - not the
network round-trip.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from decant.wines_repo import (
    repo_list_wines,
    repo_rate_wine,
    repo_save_wine,
    repo_update_wine,
)


@pytest.fixture
def mock_sb():
    """A mock Supabase client whose .update() chain is fully recordable.

    Every fluent method returns the same mock so we can assert on the
    full chain of calls (.update -> .eq -> .eq -> .execute).
    """
    sb = MagicMock()
    chain = sb.table.return_value
    chain.update.return_value = chain
    chain.eq.return_value = chain
    # Default execute response: success, one row returned.
    chain.execute.return_value = MagicMock(data=[{"id": 42, "vintage": 2021}])
    return sb


@pytest.fixture(autouse=True)
def mock_cellar_id():
    """Pin the cellar id so we can assert on what gets filtered."""
    with patch("decant.wines_repo._get_cellar_id", return_value="cellar-test"):
        yield


class TestRepoUpdateWine:

    def test_updates_allowed_field(self, mock_sb):
        result = repo_update_wine(mock_sb, 42, {"vintage": 2021})

        mock_sb.table.assert_called_once_with("wines")
        chain = mock_sb.table.return_value
        chain.update.assert_called_once_with({"vintage": 2021})
        assert result == {"id": 42, "vintage": 2021}

    def test_filters_by_id_and_cellar(self, mock_sb):
        repo_update_wine(mock_sb, 42, {"vintage": 2021})

        chain = mock_sb.table.return_value
        # Both filters must be applied - id for the row, cellar_id as
        # a defense in depth against RLS misconfiguration.
        eq_calls = chain.eq.call_args_list
        assert ("id", 42) in [call.args for call in eq_calls]
        assert ("cellar_id", "cellar-test") in [call.args for call in eq_calls]

    def test_silently_drops_unknown_fields(self, mock_sb):
        repo_update_wine(mock_sb, 42, {
            "vintage": 2021,
            "made_up_field": "x",
            "another_garbage": 42,
        })

        chain = mock_sb.table.return_value
        # Only the known field is forwarded; the other two vanish.
        chain.update.assert_called_once_with({"vintage": 2021})

    def test_silently_drops_flavor_features(self, mock_sb):
        """Flavour features must NOT be editable via this entry point.

        Changing acidity/fruitiness/body/tannin/minerality affects
        every downstream palate score (they shift the population mean
        and ideal profile). If we ever expose feature editing, it
        needs its own path with an explicit blast-radius warning.
        """
        repo_update_wine(mock_sb, 42, {
            "vintage": 2021,
            "acidity": 9.5,
            "fruitiness": 6.0,
            "body": 5.0,
            "tannin": 4.0,
            "minerality": 8.0,
        })

        chain = mock_sb.table.return_value
        chain.update.assert_called_once_with({"vintage": 2021})

    def test_silently_drops_id_and_metadata_columns(self, mock_sb):
        """Row identity (id), cellar membership (cellar_id), and
        Supabase-managed columns (created_at, updated_at) are never
        editable via this path.

        wine_name IS editable - see test_renames_wine_name. That's a
        deliberate exception: the original LLM extraction sometimes
        misses words (e.g. '1er' in a Premier Cru name) and there's
        no other way to correct it. The trade-offs are documented in
        repo_update_wine's docstring.
        """
        repo_update_wine(mock_sb, 42, {
            "vintage": 2021,
            "id": 9999,
            "cellar_id": "different-cellar",
            "created_at": "2020-01-01",
            "updated_at": "2020-01-01",
        })

        chain = mock_sb.table.return_value
        # vintage round-trips; everything else gets dropped.
        chain.update.assert_called_once_with({"vintage": 2021})

    def test_renames_wine_name(self, mock_sb):
        """wine_name is in the editable allowlist (unlike id/cellar_id).

        Pins the deliberate exception so future readers don't see
        wine_name in _EDITABLE_FIELDS and think it's a mistake.
        """
        repo_update_wine(mock_sb, 42, {
            "wine_name": "Christophe Drain Givry 1er Crausot",
        })

        chain = mock_sb.table.return_value
        chain.update.assert_called_once_with({
            "wine_name": "Christophe Drain Givry 1er Crausot",
        })

    def test_returns_empty_when_no_allowed_fields(self, mock_sb):
        """If the caller passes only garbage, we never hit Supabase.

        Avoids a no-op UPDATE that would still cost a round-trip.
        """
        result = repo_update_wine(mock_sb, 42, {
            "made_up": "x",
            "acidity": 9.0,  # disallowed
        })

        assert result == {}
        mock_sb.table.assert_not_called()

    def test_returns_empty_when_supabase_returns_no_rows(self, mock_sb):
        """E.g. the wine doesn't exist or belongs to another cellar.

        The cellar_id filter would silently exclude rows the caller
        can't update; we return {} so the caller can surface a
        'not found' state to the user.
        """
        chain = mock_sb.table.return_value
        chain.execute.return_value = MagicMock(data=[])

        result = repo_update_wine(mock_sb, 9999, {"vintage": 2021})

        assert result == {}

    def test_accepts_all_editable_metadata_fields(self, mock_sb):
        """The full editable field set should round-trip in one call."""
        fields = {
            "wine_name": "Test Wine 1er Cru",
            "vintage": 2021,
            "producer": "Domaine Test",
            "region": "Burgundy",
            "country": "France",
            "price": 25.0,
            "notes": "Crisp, mineral",
            "wine_color": "White",
            "is_sparkling": False,
            "is_natural": True,
            "sweetness": "Dry",
        }
        repo_update_wine(mock_sb, 42, fields)

        chain = mock_sb.table.return_value
        chain.update.assert_called_once_with(fields)

    def test_accepts_partial_update(self, mock_sb):
        """Only the fields you pass should be sent."""
        repo_update_wine(mock_sb, 42, {"vintage": 2021, "notes": "Updated"})

        chain = mock_sb.table.return_value
        chain.update.assert_called_once_with({"vintage": 2021, "notes": "Updated"})

    def test_gaps_are_stored_as_missing(self, mock_sb):
        """The UI fills gaps with 0 and "Unknown". Neither may reach the database."""
        repo_update_wine(mock_sb, 42, {"vintage": 0.0, "price": 0.0, "region": "Unknown"})
        chain = mock_sb.table.return_value
        chain.update.assert_called_once_with({"price": None, "region": None, "vintage": None})


class FakeTable:
    """Records writes and answers each execute() with the next queued rows."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def table(self, name):
        self.calls.append(("table", name))
        return self

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, *args))
            return self
        return record

    def execute(self):
        return MagicMock(data=self.replies.pop(0))


class TestRatings:

    def test_list_shows_the_latest_rating_whoever_typed_it(self):
        sb = FakeTable([[
            {"id": 1, "tastings": [
                {"id": 12, "score": 7.0, "liked": True},
                {"id": 10, "score": 5.0, "liked": False},
            ]},
            {"id": 2, "score": 8.0, "liked": True, "tastings": []},
        ]])
        wines = repo_list_wines(sb).set_index("id")
        assert (wines.score[1], wines.liked[1], wines.tasting_id[1]) == (7.0, True, 12)
        # The score column from before the move is not read any more.
        assert wines.score.isna()[2] and wines.liked[2] is None

    def test_new_wine_is_stored_without_the_rating(self):
        sb = FakeTable([[], [{"id": 5}], [{"id": 50}]])
        row, is_new = repo_save_wine(
            sb, {"id": 99, "wine_name": "X", "vintage": 0, "score": 1.0, "acidity": 7.0}, 8.0, True
        )
        inserts = [c[1] for c in sb.calls if c[0] == "insert"]
        assert inserts == [
            {"wine_name": "X", "vintage": None, "acidity": 7.0, "cellar_id": "cellar-test"},
            {"wine_id": 5, "score": 8.0, "liked": True},
        ]
        assert ("is_", "vintage", "null") in sb.calls
        assert (row["id"], is_new) == (5, True)

    def test_known_wine_gets_a_second_rating_not_a_second_entry(self):
        sb = FakeTable([[{"id": 5}], [{"id": 51}]])
        _, is_new = repo_save_wine(sb, {"wine_name": "X", "vintage": 2020}, 8.0, True)
        assert not is_new
        assert [c[1] for c in sb.calls if c[0] == "insert"] == [
            {"wine_id": 5, "score": 8.0, "liked": True}
        ]

    def test_rating_can_be_changed_and_removed(self):
        sb = FakeTable([[{"id": 9}], [{"id": 9}]])
        repo_rate_wine(sb, 5, 6.0, False, tasting_id=9)
        repo_rate_wine(sb, 5, None, None, tasting_id=9)
        assert ("update", {"score": 6.0, "liked": False}) in sb.calls
        assert ("delete",) in sb.calls
        assert sb.calls.count(("eq", "id", 9)) == 2

    def test_silently_refused_rating_raises(self):
        with pytest.raises(RuntimeError):
            repo_rate_wine(FakeTable([[]]), 5, 6.0, True, tasting_id=9)


def test_database_grants_match_what_the_app_writes():
    """A column missing from the grants would make every save fail."""
    import re
    from pathlib import Path

    from decant.wines_repo import _EDITABLE_FIELDS, _FEATURES

    sql = (Path(__file__).parent.parent / "sql" / "personal_ratings.sql").read_text("utf-8")

    def granted(action):
        columns = re.search(rf"GRANT {action} \(([^)]*)\) ON public\.wines", sql).group(1)
        return {column.strip() for column in columns.split(",")}

    web_only = {"grape", "saved_at", "bought_at"}
    assert granted("UPDATE") == _EDITABLE_FIELDS | web_only
    assert granted("INSERT") == (_EDITABLE_FIELDS - {"photo_path"}) | _FEATURES | {"cellar_id"} | web_only
