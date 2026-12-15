"""ReCoVeR's language vectors: r_L(j) = mu_L(j) - (the mean over languages), mu_L(j) the mean hidden state j over the
tokens (the first excluded) of FLORES-200 sentences in L. The centring cancels in r_T - r_S, so the vector of a pair
is mu_T(j) - mu_S(j) at every hidden state j, here from the same 997 FLORES-200 dev sentences and
langsteer.model.Model.mean_states as those of POLS. As in their code, the vector of the last block is the mean of the
model's last hidden state, which Hugging Face returns after the final norm."""
from langsteer.languages import flores


def means(model, langs):
    """{lang: [n_layers + 1, d]} on the CPU: the mean of every hidden state over the FLORES-200 dev sentences."""
    return {L: model.mean_states(flores(L)).cpu() for L in langs}


def vector(mu, src, tgt):
    """[n_layers + 1, d]: r_T - r_S at every hidden state (normalised and scaled by recover.hooks.Recover)."""
    return mu[tgt] - mu[src]
