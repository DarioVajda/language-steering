"""The language vectors of POLS: v_(S->T)(l) = mu_T(l) - mu_S(l), mu_L(l) the mean output of decoder block l over the
tokens of the 997 FLORES-200 dev sentences in L, the first token of each (the attention sink) excluded
(langsteer.model.Model.mean_states)."""
from langsteer.languages import flores


def language_means(model, langs):
    """{lang: [n_layers + 1, d]}: the mean hidden state of each language's FLORES-200 dev sentences, at every
    layer (index l: the output of block l; 0: the embeddings)."""
    return {L: model.mean_states(flores(L)) for L in langs}


def vector(mu, layer, src, tgt, alpha=1):
    """alpha * v_(src->tgt)(layer), from the means mu {lang: {layer: [d]}} (or {lang: [n_layers + 1, d]})."""
    return alpha * (mu[tgt][layer] - mu[src][layer])
