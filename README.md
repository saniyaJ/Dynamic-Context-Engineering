# Dynamic Context Egnineering 
The Dynamic Context is there by user query adding layers of search term. A planning agent is created that lets users search for food in plain language, including **and**, **or** and **not**. It splits a message into single search terms, searches them, and combines the results into one list.

The project uses an [Vector Search Agent](https://github.com/saniyaJ/Vector-Search-agent) as its base: the planning agents add another layer of dynamic conext by more complex queries being added.

## How it works

1. **Plan:** LLM model splits the message into search terms. Each term has an operator that joins it to the next one; the last term has none.
2. **Search:** Each term the user wants is searched in Qdrant. Rating and location filters apply to every search.
3. **Combine:** The results are joined from left to right:
   - **or** adds the products of the next term.
   - **and** keeps only products found for both terms.
   - **not** removes products whose name or description mentions the next term.
4. **Return:** The user gets up to 12 products.

A dietary preference stays with each food it applies to, so "vegan sushi and rice" becomes "vegan sushi" and "vegan rice".

## Which file handles it

`planning.py` contains the planning agent. `POST /search` in `main.py` calls it, and it uses `search.py` to search Qdrant.

## Examples

| User query | Terms and operators from the LLM | What the user gets |
|---|---|---|
| "indian or mexican food" | indian food → **or** → mexican food | Indian and Mexican products |
| "vegan sushi and rice" | vegan sushi → **and** → vegan rice | Products found for both terms |
| "sushi without salmon" | sushi → **not** → salmon | Sushi that does not mention salmon |
| "indian or chinese food but no peanuts" | indian food → **or** → chinese food → **not** → peanuts | Indian and Chinese products that do not mention peanuts |

Framework used : Langchain

Model used : OpenAI (gpt 6 luna)
