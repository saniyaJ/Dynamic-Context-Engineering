"""
Planning agent for food search.
1. An OpenAI model splits the user's message into single search terms joined by
   and / or / not.
2. Every wanted term is searched in Qdrant.
3. The results are combined from left to right:
       or  : dishes from either side, with an equal share for each side
       and : dishes found for both terms
       not : the results so far, without dishes whose text mentions the term
"""
from dotenv import load_dotenv
# Load .env file
load_dotenv()
import logging
import re
from itertools import zip_longest
from typing import List, Literal, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

from search import Product, SearchFood

logger = logging.getLogger(__name__)

# Embedding model used when the data was uploaded (must match upload.py)
EMBEDDING_MODEL = "BAAI/bge-m3"
PLANNER_MODEL = "gpt-6-luna"

MAX_RESULTS = 12
# "and" / "not" throw dishes away, so they start from a longer list
CANDIDATE_LIMIT = 100
# By default search_query returns only the best dish of each restaurant. If "and" / "not"
# throws that one away, the other dishes should still have a chance.
CANDIDATE_GROUP_SIZE = 5
# Vector search always returns something, even when nothing really fits. For "and", a dish
# only counts if it scores at least this share of the best score for its term.
# Raise it for stricter "and" results, lower it for more.
AND_SCORE_RATIO = 0.8


# No min/max limits here: OpenAI's strict JSON schema does not support them on every
# field, so the values are cleaned in Python instead.
class SearchQuery(BaseModel):
    query: str = Field(description="One search term, for example 'vegan sushi'")
    operator: Optional[Literal["and", "or", "not"]] = Field(
        description="Operator between this term and the NEXT term. null for the last term"
    )
    exclude_words: List[str] = Field(
        description="Only for a term that comes right after 'not': words that show a dish contains it. "
                    "Empty list for every other term"
    )

    @field_validator("operator", mode="before")
    @classmethod
    def lowercase(cls, value):
        if not isinstance(value, str):
            return value
        value = value.strip().lower()
        return None if value in ("", "none", "null") else value


class RoutePlan(BaseModel):
    searchQuery: List[SearchQuery] = Field(description="All search terms, in order")


ROUTING_PROMPT = """You help customers search for food. Break the user's message into single search terms.

A single search term is an optional dietary preference plus one cuisine, dish, drink or dessert.
Repeat a shared preference in every term it applies to: "vegan sushi and rice" becomes "vegan sushi" and "vegan rice".
Words that describe one dish stay in one term: "spicy chicken noodles" is one term.
Keep the user's own words. Leave out ratings, distances and places, they are filtered separately.

Each term has an operator that connects it to the NEXT term. The last term has null.
- or: the user is happy with either one
- and: one dish must fit both terms
- not: the NEXT term must be left out ("without", "no", "except", "but not")

Operators are applied from left to right. A "not" removes its term from everything before it, so put it
straight after what it applies to.
The first term is always something the user wants. If the message only says what to avoid, use "food" as the first term.

For a term that comes after "not", fill exclude_words with lowercase words that show a dish contains it:
the term, its plural, its common kinds, and translations, because menus are in many European languages
and Japanese. Use words that would not appear in unrelated dishes. For all other terms return an empty list.

Examples:
"indian or chinese or mexican food"
-> indian food (or), chinese food (or), mexican food (null)
"vegan sushi and rice"
-> vegan sushi (and), vegan rice (null)
"sushi without salmon"
-> sushi (not), salmon (null, exclude_words: salmon, lax, laks, lohi, lachs, losos, sake nigiri, サーモン)
"something without nuts"
-> food (not), nuts (null, exclude_words: nut, nuts, peanut, almond, cashew, hazelnut, walnut, pistachio, ...)
"""


def clean_plan(plan: Optional[RoutePlan]) -> List[SearchQuery]:
    """Drop empty terms and repair operators, so that only the last one is None."""
    if plan is None:
        return []
    terms = [t for t in plan.searchQuery if t.query.strip()]
    for term in terms[:-1]:
        if term.operator is None:
            logger.warning(f"No operator after '{term.query}', using 'or'")
            term.operator = "or"
    if terms:
        terms[-1].operator = None  # nothing follows the last term
    return terms


def mentions(product: Product, words: List[str]) -> bool:
    """True if the dish name or description contains one of the words."""
    text = f"{product.product_name} {product.description}".casefold()
    for word in words:
        word = word.strip().casefold()
        if not word:
            continue
        if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", word):
            found = word in text  # Japanese has no spaces between words
        elif len(word) < 4:
            found = re.search(rf"\b{re.escape(word)}\b", text)  # "ham" is not "hamburger"
        else:
            found = re.search(rf"\b{re.escape(word)}", text)  # "salmon" also finds "salmons"
        if found:
            return True
    return False


def combine_and(left: List[Product], right: List[Product]) -> List[Product]:
    """Products that are in both lists."""
    right_ids = {p.id for p in right}
    return [p for p in left if p.id in right_ids]


def combine_not(products: List[Product], words: List[str]) -> List[Product]:
    """Products that do not mention any of the words."""
    return [p for p in products if not mentions(p, words)]


def combine_or(branches: List[List[Product]], limit: int = MAX_RESULTS) -> List[Product]:
    """Take products from each list in turn, each product once."""
    products = {}
    for row in zip_longest(*branches):
        for p in row:
            if p is not None:
                products.setdefault(p.id, p)
    return list(products.values())[:limit]


class Planning:
    def __init__(self, model_name=PLANNER_MODEL, search_food: Optional[SearchFood] = None):
        """
        Args:
            model_name: OpenAI model that writes the plan
            search_food: An existing SearchFood, so the embedding model is not loaded twice
        """
        llm = ChatOpenAI(model=model_name, reasoning_effort="low", max_completion_tokens=3000,
                         timeout=20, max_retries=1)
        prompt = ChatPromptTemplate.from_messages([("system", ROUTING_PROMPT), ("human", "{message}")])
        self.client = prompt | llm.with_structured_output(RoutePlan, method="json_schema", include_raw=True)
        self.search_food = search_food or SearchFood(EMBEDDING_MODEL)

    def plan(self, query: str) -> List[SearchQuery]:
        """Split the message into search terms. Empty list if the model fails."""
        try:
            response = self.client.invoke({"message": query})
        except Exception as e:
            logger.error(f"Planner call failed: {e}")
            return []
        if response["parsing_error"]:
            logger.error(f"Planner answer could not be read: {response['parsing_error']}")
        terms = clean_plan(response["parsed"])
        logger.info(f"Plan: {[(t.query, t.operator, t.exclude_words) for t in terms]}")
        return terms

    def _search(self, query: str, operators: list, filters: dict) -> List[Product]:
        """Search one term, best product first."""
        deep = "and" in operators or "not" in operators
        products = self.search_food.search_query(
            query=query,
            limit=CANDIDATE_LIMIT if deep else MAX_RESULTS,
            group_size=CANDIDATE_GROUP_SIZE if deep else 1,
            raise_errors=True,
            **filters,
        )
        products.sort(key=lambda p: p.score, reverse=True)
        if "and" in operators and products:
            minimum = AND_SCORE_RATIO * products[0].score
            products = [p for p in products if p.score >= minimum]
        return products

    def run(self, query: str, rating=None, lat=None, lon=None, radius_km=None) -> List[Product]:
        """
        Plan the query, search every term and combine the results.

        Returns:
            List of Product objects, at most MAX_RESULTS

        Raises:
            ValueError: If rating or the location values are invalid
            Exception: If a Qdrant search fails
        """
        filters = {"rating": rating, "lat": lat, "lon": lon, "radius_km": radius_km}
        terms = self.plan(query)
        if not terms:
            logger.warning("No plan, searching the whole message instead")
            return self.search_food.search_query(query=query, raise_errors=True, **filters)

        operators = [t.operator for t in terms]

        # One product list per "or" side. "and" / "not" apply to every list so far.
        branches = [self._search(terms[0].query, operators, filters)]
        for i, term in enumerate(terms[1:], 1):
            operator = operators[i - 1]  # the operator of the previous term joins it to this one
            if operator == "not":
                words = [term.query] + term.exclude_words
                branches = [combine_not(b, words) for b in branches]
                continue
            products = self._search(term.query, operators, filters)
            if operator == "and":
                branches = [combine_and(b, products) for b in branches]
            else:
                branches.append(products)

        return combine_or(branches)
