"""Fill in the four entry points. Put run-specific settings in config JSON."""


def split(document, token_starts, config):
    """Return (start, end) character intervals within document['text']."""
    raise NotImplementedError("Implement your pre-index splitting strategy")


def retrieve(query, index, k, config):
    """Return up to k distinct passage IDs in rank order."""
    raise NotImplementedError("Implement retrieval from index statistics and vectors")


def select(question, candidates, tools, config):
    """Return an ordered subset of candidate IDs under tools.context_budget."""
    raise NotImplementedError("Implement your context selection strategy")


def solve(question, tools, config):
    """Use the available tools and return passage IDs for the fixed reader."""
    raise NotImplementedError("Implement your single- and multi-round workflows")
