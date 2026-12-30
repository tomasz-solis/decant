"""Wine preference predictor using in-context learning with OpenAI."""

import os
import json
import re
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIError
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from decant.schema import WineFeatures, WineExtraction
from decant.palate_engine import PalateEngine, PalateScore
from decant.config import OPENAI_MODEL, OPENAI_TEMPERATURE, OPENAI_SEED
from decant.palate_formula import add_palate_features_to_dataframe
from decant.error_handling import LLMError
from decant.rate_limiter import get_global_limiter, RateLimitError as RLError
from decant.utils import (
    sanitize_text_input,
    safe_divide,
    handle_api_error,
    validate_wine_features,
    Constants,  # Legacy support
    logger,
    _llm_cache
)


class PalateMatch(BaseModel):
    """LLM output for wine recommendation with structured validation."""

    match_score: float = Field(
        ...,
        ge=0,
        le=100,
        description="Match score from 0-100 indicating palate compatibility"
    )
    qualitative_analysis: str = Field(
        ...,
        description="Detailed analysis of how the wine compares to preferred wines"
    )
    key_alignment: str = Field(
        ...,
        description="What aspects align with preferences"
    )
    key_concerns: str = Field(
        ...,
        description="What aspects might not align with preferences"
    )
    recommendation: str = Field(
        ...,
        description="Final recommendation (e.g., 'Strong Match', 'Avoid', 'Worth Trying')"
    )


class VinoPredictor:
    """Wine preference predictor using in-context learning."""

    def __init__(self, history_df: pd.DataFrame):
        """Initialise the predictor with a pre-loaded wine history.

        The caller owns data loading. This decouples the predictor from
        any specific storage backend and makes it testable with synthetic
        DataFrames.

        Args:
            history_df: Wine history with the schema produced by
                `decant.services.data_access.load_history`. May be empty.
        """
        load_dotenv()

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")

        self.client = OpenAI(api_key=api_key)

        self.rate_limiter = get_global_limiter(
            requests_per_minute=20,
            requests_per_hour=500,
            cost_limit_per_hour=5.0,
        )
        logger.info("Rate limiter initialized for API cost protection")

        self.df = history_df if history_df is not None else pd.DataFrame()
        logger.info(f"VinoPredictor initialised with {len(self.df)} wines")

        self._refresh_context()

    def refresh_context(self, history_df: pd.DataFrame) -> None:
        """Refresh ICL context with a fresh history DataFrame.

        Call this after adding wines to keep the in-context examples
        in sync with the latest data. The caller passes the new
        DataFrame explicitly; no disk reads happen here.
        """
        self.df = history_df if history_df is not None else pd.DataFrame()
        self._refresh_context()

    def _refresh_context(self) -> None:
        """Recompute liked/disliked example sets from self.df."""
        try:
            self.liked_examples = self._select_liked_examples()
            self.disliked_examples = self._select_disliked_examples()
            logger.info(
                f"Context: {len(self.liked_examples)} liked + "
                f"{len(self.disliked_examples)} disliked wines"
            )
        except Exception as e:
            logger.error(f"Error refreshing context: {e}")
            self.liked_examples = pd.DataFrame()
            self.disliked_examples = pd.DataFrame()

    def _select_liked_examples(self, top_n: int = 3, target_wine: Optional[dict] = None) -> pd.DataFrame:
        """Select top N liked wines, optionally prioritizing matching style attributes."""
        if len(self.df) == 0:
            return pd.DataFrame()

        liked_df = self.df[self.df['liked'].eq(True)].copy()

        if len(liked_df) == 0:
            return pd.DataFrame()

        liked_df = add_palate_features_to_dataframe(liked_df)

        if target_wine and 'wine_color' in liked_df.columns:
            if 'wine_color' in target_wine and 'wine_color' in liked_df.columns:
                color_match = liked_df['wine_color'] == target_wine['wine_color']
                liked_df.loc[color_match, 'palate_score'] += Constants.COLOR_MATCH_BONUS

            if 'sweetness' in target_wine and 'sweetness' in liked_df.columns:
                sweetness_match = liked_df['sweetness'] == target_wine['sweetness']
                liked_df.loc[sweetness_match, 'palate_score'] += Constants.SWEETNESS_MATCH_BONUS

            if 'is_sparkling' in target_wine and 'is_sparkling' in liked_df.columns:
                sparkling_match = liked_df['is_sparkling'] == target_wine['is_sparkling']
                liked_df.loc[sparkling_match, 'palate_score'] += Constants.SPARKLING_MATCH_BONUS

        # Sort by palate score and take top N
        top_liked = liked_df.nlargest(min(top_n, len(liked_df)), 'palate_score')

        return top_liked

    def _select_disliked_examples(self, bottom_n: int = 2) -> pd.DataFrame:
        """Select bottom N disliked wines based on palate formula."""
        if len(self.df) == 0:
            return pd.DataFrame()

        disliked_df = self.df[self.df['liked'].eq(False)].copy()

        if len(disliked_df) == 0:
            return pd.DataFrame()

        disliked_df = add_palate_features_to_dataframe(disliked_df)

        # Take wines with lowest palate score
        return disliked_df.nsmallest(min(bottom_n, len(disliked_df)), 'palate_score')

    def _build_context_prompt(self, features: WineFeatures) -> str:
        """Build in-context learning prompt with liked/disliked examples."""
        prompt = """You are a wine sommelier analyzing palate compatibility based on tasting history.

## LIKED WINES OK
"""

        # Add liked examples with derived features
        for idx, (_, wine) in enumerate(self.liked_examples.iterrows(), 1):
            acidity_body_ratio = safe_divide(
                wine['acidity'],
                wine['body'] + Constants.ACIDITY_BODY_EPSILON,
                default=wine['acidity']
            )
            prompt += f"""
{idx}. {wine['producer']} ({wine.get('vintage', 'NV')}) - €{wine['price']:.2f}
   Acidity: {wine['acidity']}/10, Minerality: {wine['minerality']}/10, Fruitiness: {wine['fruitiness']}/10
   Tannin: {wine['tannin']}/10, Body: {wine['body']}/10, A/B Ratio: {acidity_body_ratio:.2f}
"""

        # Add disliked examples if available
        if len(self.disliked_examples) > 0:
            prompt += "\n## DISLIKED WINES Failed\n"

            for idx, (_, wine) in enumerate(self.disliked_examples.iterrows(), 1):
                acidity_body_ratio = safe_divide(
                    wine['acidity'],
                    wine['body'] + Constants.ACIDITY_BODY_EPSILON,
                    default=wine['acidity']
                )
                prompt += f"""
{idx}. {wine['producer']} ({wine.get('vintage', 'NV')}) - €{wine['price']:.2f}
   Acidity: {wine['acidity']}/10, Minerality: {wine['minerality']}/10, Fruitiness: {wine['fruitiness']}/10
   Tannin: {wine['tannin']}/10, Body: {wine['body']}/10, A/B Ratio: {acidity_body_ratio:.2f}
"""

        # Add new wine to evaluate
        acidity_body_ratio_new = safe_divide(
            features.acidity,
            features.body + Constants.ACIDITY_BODY_EPSILON,
            default=features.acidity
        )
        prompt += f"""
---

## NEW WINE TO EVALUATE:
Acidity: {features.acidity}/10, Minerality: {features.minerality}/10, Fruitiness: {features.fruitiness}/10
Tannin: {features.tannin}/10, Body: {features.body}/10, A/B Ratio: {acidity_body_ratio_new:.2f}

Analyze how this wine compares to preferences. Focus on:
1. Patterns in liked vs disliked wines (especially Acidity/Body ratio)
2. Feature alignment with preferred profile
3. Potential concerns

Provide JSON with: match_score (0-100), qualitative_analysis, key_alignment, key_concerns, recommendation
"""

        return prompt

    def extract_wine_data(self, wine_name: str) -> WineExtraction:
        """Extract complete wine data from a wine name using LLM.

        Cached by wine name. The LLM is not truly deterministic even at
        temperature 0 with a fixed seed, so re-extracting the same wine
        would otherwise return slightly different flavour features each
        time - which made the downstream palate score visibly unstable
        (the same wine scored 84% then 95% across renders). Caching the
        first extraction freezes the result for that name.

        The prompt describes the wine only. Past ratings stay out of it, because
        they would pull the features towards what the user already likes.
        """
        # Sanitize input
        wine_name = sanitize_text_input(wine_name)

        # Cache by name. Frozen on first extraction; re-checks reuse it.
        # Raise the version when the prompt changes, so older answers are ignored.
        cache_key = f"winedata_v3_{wine_name}"
        cached = _llm_cache.get(cache_key, OPENAI_MODEL)
        if cached:
            logger.info("Using cached wine-data extraction")
            return WineExtraction(**cached)

        prompt = f"""Extract wine information from this wine name.

WINE NAME: {wine_name}

Infer all attributes using wine knowledge.

## REQUIRED FIELDS:

### Basic Info
1. wine_name: Full name. Include a year only if WINE NAME has one
2. producer: Winery name
3. vintage: The year in WINE NAME, or null if there is none. NEVER guess it
4. notes: Professional tasting notes based on typical characteristics
5. score: Your quality rating 1-10 based on wine knowledge and reputation

### WINE ORIGIN (MANDATORY - NEVER LEAVE BLANK)
6. country: Country of origin - REQUIRED
7. region: Specific wine region/appellation - REQUIRED

### HIGH-DIMENSIONAL ATTRIBUTES
8. wine_color: MUST be one of: "White", "Red", "Rosé", "Orange"
9. is_sparkling: Boolean (True/False)
10. is_natural: Boolean (True/False)
11. sweetness: MUST be one of: "Dry", "Medium-Dry", "Medium-Sweet", "Sweet"

### Core 5 Flavor Features (1-10 scale)
12. acidity: 1-10 (crisp/tart = high)
13. minerality: 1-10 (stony/saline = high)
14. fruitiness: 1-10 (fruit-forward = high)
15. tannin: 1-10 (grippy = high, whites typically 1-3)
16. body: 1-10 (full-bodied = high)

Warning: NEVER DEFAULT TO 5/10 - Use regional and varietal knowledge to infer accurate values.

Return JSON only with these exact field names.
"""

        try:
            messages = [
                {"role": "system", "content": "You are a wine expert with encyclopedic knowledge of wines, producers, and regions. Return JSON only."},
                {"role": "user", "content": prompt}
            ]

            response = self._call_openai_with_retry(messages)
            # The model still guesses years at times. Keep only one the person typed.
            year = str(response.get("vintage") or "")
            if year not in re.findall(r"\d{4}", wine_name):
                response["vintage"] = None
                if year:
                    response["wine_name"] = response["wine_name"].replace(year, "").strip()
            extraction = WineExtraction(**response)
            # Freeze this extraction so re-checking the same name returns
            # identical features (and thus an identical score).
            _llm_cache.set(cache_key, OPENAI_MODEL, response)
            logger.info(f"Extracted wine data: {extraction.wine_name} ({extraction.producer})")
            return extraction

        except Exception as e:
            error_msg = f"Failed to extract wine data from name '{wine_name}': {str(e)}"
            logger.error(error_msg)
            raise LLMError(error_msg) from e

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((RateLimitError, APIError)),
        reraise=True
    )
    def _call_openai_with_retry(self, messages: list, response_format: dict = None) -> dict:
        """Call OpenAI API with retry on transient errors."""
        try:
            try:
                self.rate_limiter.check_and_increment()
            except RLError as e:
                logger.error(f"Rate limit exceeded: {e}")
                # Get current stats for user feedback
                stats = self.rate_limiter.get_stats()
                raise RateLimitError(
                    f"API rate limit exceeded. Current usage: "
                    f"{stats['requests_per_minute']}/{stats['limits']['requests_per_minute_limit']} req/min, "
                    f"{stats['requests_per_hour']}/{stats['limits']['requests_per_hour_limit']} req/hour, "
                    f"${stats['cost_per_hour']:.2f}/${stats['limits']['cost_per_hour_limit']:.2f}/hour. "
                    f"Please wait before retrying."
                )

            logger.debug("Calling OpenAI API...")
            completion = self.client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                response_format=response_format or {"type": "json_object"},
                temperature=OPENAI_TEMPERATURE,
                seed=OPENAI_SEED,
            )

            if hasattr(completion, 'usage'):
                input_tokens = completion.usage.prompt_tokens
                output_tokens = completion.usage.completion_tokens
                estimated_cost = (input_tokens * 0.000005) + (output_tokens * 0.000015)
                self.rate_limiter.record_cost(
                    cost=estimated_cost,
                    model=OPENAI_MODEL,
                    tokens=input_tokens + output_tokens
                )
                logger.debug(f"API cost: ${estimated_cost:.4f} ({input_tokens + output_tokens} tokens)")

            response_content = completion.choices[0].message.content
            logger.debug("OpenAI API call successful")
            return json.loads(response_content)

        except RateLimitError as e:
            logger.warning(f"Rate limit hit, retrying... ({e})")
            raise
        except APIError as e:
            logger.error(f"OpenAI API error: {e}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            raise ValueError("Invalid JSON response from API")
        except Exception as e:
            handle_api_error(e, "OpenAI API call")
            raise

    def extract_features(self, tasting_notes: str) -> Optional[WineFeatures]:
        """Extract numerical features from tasting notes using LLM (cached)."""
        # Sanitize input
        tasting_notes = sanitize_text_input(tasting_notes, max_length=Constants.MAX_TEXT_INPUT_LENGTH)

        if not tasting_notes:
            logger.error("Empty tasting notes after sanitization")
            return None

        # Check cache first
        cache_key = f"features_{tasting_notes}"
        cached = _llm_cache.get(cache_key, OPENAI_MODEL)
        if cached:
            logger.info("Using cached feature extraction")
            return WineFeatures(**cached)

        prompt = f"""Analyze these wine tasting notes and extract numerical features on a 1-10 scale:

TASTING NOTES:
{tasting_notes}

Rate each feature:
- Acidity: 1=low/flat, 10=very high/crisp
- Minerality: 1=none, 10=very mineral/saline
- Fruitiness: 1=subtle, 10=very fruity
- Tannin: 1=soft/none, 10=firm/grippy
- Body: 1=light, 10=full-bodied

Return as JSON with fields: acidity, minerality, fruitiness, tannin, body, reasoning
"""

        try:
            messages = [
                {"role": "system", "content": "You are a wine expert extracting features from tasting notes. Return JSON only."},
                {"role": "user", "content": prompt}
            ]

            data = self._call_openai_with_retry(messages)
            features = WineFeatures(**data)

            # Cache result
            _llm_cache.set(cache_key, OPENAI_MODEL, data)

            logger.info(f"Features extracted: Acid={features.acidity}, Mineral={features.minerality}")
            return features

        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            return None

    def calculate_palate_score(
        self,
        wine_features: dict,
        wine_color: str
    ) -> PalateScore:
        """
        Calculate dual-metric palate score using PalateEngine.

        Args:
            wine_features: Dict with acidity, fruitiness, body, tannin, minerality
            wine_color: Wine color for color-specific matching

        Returns:
            PalateScore with both metrics and detailed explanation
        """
        # Validate features
        if not validate_wine_features(wine_features):
            logger.error("Invalid wine features")
            # Return neutral score
            return PalateScore(
                palate_match=50.0,
                likelihood_score=50.0,
                n_samples=0,
                confidence_factor=0.0,
                verdict="Invalid Features",
                explanation="Feature validation failed"
            )

        try:
            # Initialize PalateEngine with current history
            engine = PalateEngine(self.df)

            # Calculate dual-metric score
            score = engine.calculate_match(wine_features, wine_color)

            return score
        except Exception as e:
            logger.error(f"Error calculating palate score: {e}")
            # Return neutral score on error
            return PalateScore(
                palate_match=50.0,
                likelihood_score=50.0,
                n_samples=0,
                confidence_factor=0.0,
                verdict="Calculation Error",
                explanation=f"Error: {str(e)}"
            )
