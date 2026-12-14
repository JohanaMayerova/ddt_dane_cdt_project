import augmenty
import spacy
from spacy.tokens import Span
from spacy.training import Example


def keep_span_groups(augmenter):
    """Run an augmenter on docs with span groups (doc.spans), which augmenty can't copy.

    The spans are removed before augmenting and restored afterwards by token
    position. That's only valid when the augmenter keeps the token count, so if
    it doesn't, the example is passed through unaugmented.
    """
    def _augment(nlp, example):
        ref = example.reference
        saved = {key: [(s.start, s.end, s.label_) for s in group]
                 for key, group in ref.spans.items()}
        if not saved:                          
            yield from augmenter(nlp, example)
            return

        ref_plain = ref.copy()
        ref_plain.spans.clear()
        for e in augmenter(nlp, Example(example.predicted, ref_plain)):
            new_ref = e.reference
            if len(new_ref) != len(ref):
                yield example
                continue
            for key, spans in saved.items():
                new_ref.spans[key] = [Span(new_ref, s, t, label=l) for s, t, l in spans]
            yield e
    return _augment


@spacy.registry.augmenters("dacy_robustness_augmenter")
def create_robustness_augmenter(prob: float = 0.03):
    keystroke_aug = augmenty.load("keystroke_error_v1", keyboard="da_qwerty_v1", level=prob)
    char_swap_aug = augmenty.load("char_swap_v1", level=prob)
    start_casing_aug = augmenty.load("random_starting_case_v1", level=prob)
    spelling_error_aug = augmenty.combine([char_swap_aug, keystroke_aug, start_casing_aug])

    upper_noun_aug = augmenty.load("da_historical_noun_casing_v1", level=0.5)
    æøå_aug = augmenty.load("da_æøå_replace_v1", level=0.5)
    historical_aug = augmenty.combine([æøå_aug, upper_noun_aug])

    spelling_doc = augmenty.set_doc_level(spelling_error_aug, level=0.2)
    historical_doc = augmenty.set_doc_level(historical_aug, level=0.1)
    return keep_span_groups(augmenty.combine([spelling_doc, historical_doc]))