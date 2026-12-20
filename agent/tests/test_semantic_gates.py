"""Offline regression for the one L5 semantic gate: joint attribution consistency.

Each case calls `publication.evaluate` on minimal hand-built records and never runs a model. The gate
reads structured claim fields only; the pragmatic readings behind them (example-only mentions, generic
metrics, shared techniques) belong to the prompts and L4 and are not asserted here.
"""
from __future__ import annotations

import unittest

from agent.contracts import (
    CitationEdge,
    CitationEvaluation,
    CitationSemantics,
    Claim,
    Evidence,
    EvidenceLocator,
    VerificationRecord,
    WorkVersion,
    project_semantics_to_legacy,
)
from agent.impact import tier
from agent.metrics import is_explicit_target_positive_evaluation
from agent.publication import PublicationPolicy, archival_publication_policy, evaluate, gate_joint_attribution

GATE_FLAG = "enforce_joint_attribution_consistency"
LGESQL = "W3175488485"
LGESQL_VERSION = "ver:W3175488485:2021"
LGESQL_ABSTRACT = (
    "we propose a Line Graph Enhanced Text-to-SQL (LGESQL) model to mine the underlying relational "
    "features without constructing metapaths."
)
ARSPIDER_PHRASE = "state-of-the-art baseline models"
# The V3.1 pair: the baseline claim explains that the wording covers both models, and L4 pinned the
# extension claim's evaluation to the shorter verbatim phrase.
JOINT_BASIS = (
    "The phrase 'state-of-the-art baseline models' is applied jointly to both LGESQL [4] and S2 SQL [12] "
    "as a grouped pair, not singled out for LGESQL alone."
)
L4_PHRASE = "state-of-the-art"


def _ev(eid, kind, work_id, version_id, quote, *, page=1):
    locator = (
        EvidenceLocator(kind="pdf_char_range", page=page, char_start=10, char_end=10 + len(quote))
        if kind != "date"
        else EvidenceLocator(kind="metadata_record", note="test")
    )
    return Evidence(evidence_id=eid, kind=kind, work_id=work_id, version_id=version_id, locator=locator, quote=quote)


class Case:
    """One citing edge with its shared target, date and reference evidence plus named body slices."""

    def __init__(self, citing, bodies, *, target=LGESQL, version="arXiv:2402.15012v1", abstract=LGESQL_ABSTRACT, target_version_id=LGESQL_VERSION):
        self.citing = citing
        self.edge = CitationEdge(
            edge_id=f"edge:{target}<-{citing}",
            target_work_id=target,
            citing_work_id=citing,
            version_ids=[version],
            access="ok",
            binding="bound",
            chronology="strict_post_publication",
            overlap="no_overlap_found",
        )
        stem = self.edge.edge_id
        self.evidence = [
            _ev(f"ev:contrib:{target}:1", "work_contribution", target, target_version_id, abstract),
            _ev(f"ev:date:{stem}", "date", citing, version, f"version={version} date_range=2026-01-01..2026-01-01"),
            _ev(f"ev:ref:{stem}:1", "reference_entry", citing, version, "[4] R. Cao et al. 2021. LGESQL: line graph enhanced text-to-SQL model.", page=9),
            *(_ev(f"ev:body:{stem}:{name}", "body", citing, version, quote, page=3) for name, quote in bodies.items()),
        ]
        self.versions = [WorkVersion(version_id=version, work_id=citing)]

    def support(self, *names):
        stem = self.edge.edge_id
        return [f"ev:contrib:{self.edge.target_work_id}:1", f"ev:date:{stem}", f"ev:ref:{stem}:1", *(f"ev:body:{stem}:{n}" for n in names)]

    def claim(self, number, semantics, support, *, l4=None):
        claim_id = f"claim:{self.edge.edge_id}:{number}"
        action, sentiment, sentiment_target = project_semantics_to_legacy(semantics)
        return Claim(
            claim_id=claim_id,
            edge_id=self.edge.edge_id,
            subject="Citing work",
            action=action,
            object=semantics.object,
            scope=semantics.scope,
            sentiment=sentiment,
            sentiment_target=sentiment_target,
            text="该论文引用了目标工作。",
            support_sets=[support],
            review=[
                VerificationRecord(
                    target_object_id=claim_id,
                    layer="L4_semantic",
                    check_name="debiased_l4_verifier",
                    verdict="SUPPORTED",
                    reason="supported",
                    **(l4 or {}),
                )
            ],
            status="published",
            reason="supported_by_set_0",
            semantics=semantics,
        )


ARSPIDER_BODIES = {
    "1:q1": "We conducted an empirical evaluation by using two state-of-the-art baseline models, LGESQL [4] and S2SQL [12].",
    "1:q2": "Based on the aforementioned criteria, we have selected LGESQL [4] and S 2SQL [12] as the most suitable Spider models for this experiment.",
    "2:q1": "We extend the models with two cross-lingual pre-training language encoders mBERT [8], and XLM-R [6].",
    "2:q2": "For the LGESQL model, node embedding are represented using either word embedding Glove [20] or pre-training language models such as BERT [9] and ELECTRA [5].",
    "2:q3": "As for the LGESQL model, we did not modify the model except for tokenizing the Arabic questions using the Stanza [11] Arabic version library and integrating encoders mBERT [ 8] and XLM-R [6].",
    "2:q4": "a performance of 66.63% was achieved by LGESQL + XLM-R + CSR, outperforming the high-est baseline of 65.57% achieved by LGESQL + XLM-R.",
    "2:q5": ARSPIDER_PHRASE,
}


def _ar_spider(citing="W4392182010"):
    return Case(citing, ARSPIDER_BODIES)


def _baseline(case, *, target="joint_cited_works", basis=JOINT_BASIS):
    return case.claim(
        1,
        CitationSemantics(
            object="LGESQL (line graph enhanced text-to-SQL model) as an experimental baseline",
            operation="compare",
            purpose="experimental_baseline",
            modification="none",
            evaluation=CitationEvaluation(polarity="positive", target=target, basis=basis),
        ),
        case.support("1:q1", "1:q2"),
    )


def _extension(case, *, target="target_work", basis=ARSPIDER_PHRASE, l4_phrase=L4_PHRASE):
    return case.claim(
        2,
        CitationSemantics(
            object="LGESQL as the backbone model extended with cross-lingual encoders and the CSR approach",
            operation="adapt",
            purpose="module_or_inference",
            modification="partial_component",
            evaluation=CitationEvaluation(polarity="positive", target=target, basis=basis),
        ),
        case.support("2:q1", "2:q2", "2:q3", "2:q4", "2:q5"),
        l4=dict(
            evaluated_subject="LGESQL",
            evaluation_phrase_verbatim=l4_phrase,
            evaluation_subject_alignment="target_only",
            gate_action="l4_evaluation_approved",
        ),
    )


def _policy(**overrides):
    # The switches the run path uses for a formal study.
    return PublicationPolicy(
        require_l4_for_strong_claims=True, require_independent_honor_source=True, enforce_semantics_projection_consistency=True, **overrides
    )


def _evaluate(*cases_claims):
    cases, claims = zip(*cases_claims)
    cases = list(dict.fromkeys(cases))
    result = evaluate(
        list(claims),
        [e for case in cases for e in case.evidence],
        _policy(),
        edges=[case.edge for case in cases],
        versions=[v for case in cases for v in case.versions],
    )
    return {c.claim_id: c for c in result.claims}


def _published(out, claim):
    got = out[claim.claim_id]
    if got.status != "published":
        raise AssertionError(f"{claim.claim_id} was not published: {got.status}: {got.reason}")
    return got


def _gate_events(claim):
    return [r for r in claim.review if r.check_name.startswith("semantic_gate")]


class TestJointAttribution(unittest.TestCase):
    def test_praise_shared_with_a_joint_sibling_moves_to_joint_and_keeps_the_extension(self):
        case = _ar_spider()
        out = _evaluate((case, _baseline(case)), (case, _extension(case)))
        baseline, extension = (_published(out, c) for c in (_baseline(case), _extension(case)))

        self.assertEqual((baseline.action, baseline.semantics.evaluation.target), ("compare", "joint_cited_works"))
        self.assertEqual(_gate_events(baseline), [], "the joint claim is not rewritten")
        self.assertEqual(extension.action, "extend", "the extension claim keeps its tier")
        self.assertEqual(tier(extension), 1)
        self.assertEqual((extension.sentiment, extension.sentiment_target), ("neutral", None))
        self.assertEqual(extension.semantics.evaluation.target, "joint_cited_works")
        self.assertFalse(is_explicit_target_positive_evaluation(extension))

        (event,) = _gate_events(extension)
        self.assertEqual((event.layer, event.verdict), ("L5_publication", "RESTRICT_SCOPE"))
        self.assertEqual(event.gate_action, "joint_attribution_unified")
        self.assertEqual(event.counterexample, L4_PHRASE)
        self.assertEqual(event.evaluation_subject_alignment, "joint_multiple_works")
        self.assertIn(f"shared_with=['{baseline.claim_id}']", event.reason)

    def test_same_wording_with_a_sibling_that_is_not_joint_takes_that_targets(self):
        case = _ar_spider()
        out = _evaluate((case, _baseline(case, target="citing_own_system")), (case, _extension(case)))
        extension = _published(out, _extension(case))

        self.assertEqual(extension.semantics.evaluation.target, "citing_own_system")
        self.assertEqual(_gate_events(extension)[0].evaluation_subject_alignment, "citing_own_system")

    def test_conflicting_siblings_leave_the_target_unspecified(self):
        case = _ar_spider()
        other = case.claim(
            3,
            CitationSemantics(object="LGESQL as a baseline", operation="compare", purpose="experimental_baseline", modification="none",
                              evaluation=CitationEvaluation(polarity="negative", target="other", basis=L4_PHRASE)),
            case.support("1:q1"),
        )
        out = _evaluate((case, _baseline(case, target="citing_own_system")), (case, other), (case, _extension(case)))
        extension = _published(out, _extension(case))

        self.assertEqual(extension.semantics.evaluation.target, "unspecified")

    def test_same_wording_with_the_same_target_is_untouched(self):
        case = _ar_spider()
        first = _extension(case)
        second = case.claim(
            3,
            CitationSemantics(object="LGESQL encoder layers", operation="use", purpose="module_or_inference", modification="none",
                              evaluation=CitationEvaluation(polarity="positive", target="target_work", basis=L4_PHRASE)),
            case.support("2:q2"),
        )
        out = _evaluate((case, first), (case, second))
        for claim in (first, second):
            got = _published(out, claim)
            self.assertEqual(got.semantics.evaluation.target, "target_work")
            self.assertEqual(got.sentiment, "positive")
            self.assertEqual(_gate_events(got), [])

    def test_standalone_praise_of_the_target_is_untouched(self):
        case = _ar_spider()
        out = _evaluate((case, _extension(case)))
        extension = _published(out, _extension(case))

        self.assertTrue(is_explicit_target_positive_evaluation(extension))
        self.assertEqual(tier(extension), 1)
        self.assertEqual(_gate_events(extension), [])

    def test_different_wordings_do_not_interfere(self):
        case = _ar_spider()
        out = _evaluate((case, _baseline(case, basis="The two baselines form a strong pair of systems")), (case, _extension(case)))
        extension = _published(out, _extension(case))

        self.assertEqual(extension.semantics.evaluation.target, "target_work")
        self.assertEqual(_gate_events(extension), [])

    def test_a_short_wording_needs_an_exact_match(self):
        case = _ar_spider()
        # "strong" (6 characters) inside a longer basis is not evidence of a shared evaluation ...
        out = _evaluate((case, _baseline(case, basis="Both baselines are strong performers on this benchmark")), (case, _extension(case, basis="strong", l4_phrase=None)))
        self.assertEqual(_published(out, _extension(case)).semantics.evaluation.target, "target_work")
        # ... while the same short wording recorded on both claims is.
        out = _evaluate((case, _baseline(case, basis="strong")), (case, _extension(case, basis="strong", l4_phrase=None)))
        self.assertEqual(_published(out, _extension(case)).semantics.evaluation.target, "joint_cited_works")

    def test_claims_on_different_edges_do_not_interfere(self):
        first_edge, second_edge = _ar_spider(), _ar_spider("W0000000002")
        out = _evaluate((first_edge, _baseline(first_edge)), (second_edge, _extension(second_edge)))
        extension = _published(out, _extension(second_edge))

        self.assertEqual(extension.semantics.evaluation.target, "target_work")
        self.assertEqual(_gate_events(extension), [])

    def test_a_claim_withheld_in_an_earlier_pass_is_not_rewritten(self):
        case = _ar_spider()
        withheld = _extension(case)
        withheld.support_sets[0].remove(f"ev:ref:{case.edge.edge_id}:1")
        withheld.status = "abstained"
        out = _evaluate((case, _baseline(case)), (case, withheld))

        self.assertEqual(out[withheld.claim_id].status, "abstained")
        self.assertEqual(out[withheld.claim_id].action, "extend", "a claim withheld by the ordinary checks is not rewritten")
        self.assertEqual(_gate_events(out[withheld.claim_id]), [])

    def test_pure_gate_returns_copies_and_leaves_its_inputs_alone(self):
        case = _ar_spider()
        baseline, extension = _baseline(case), _extension(case)
        decisions = gate_joint_attribution([baseline, extension])

        self.assertEqual(list(decisions), [extension.claim_id])
        self.assertEqual(extension.semantics.evaluation.target, "target_work")
        self.assertEqual(decisions[extension.claim_id][0].semantics.evaluation.target, "joint_cited_works")

    def test_cross_page_or_disjoint_span_evaluations_do_not_interfere(self):
        # Same edge, same evaluative phrase ("state-of-the-art baseline models"), sharing date/ref/contrib
        # and even a non-evaluative body slice, but the two evaluations live on different pages or disjoint spans.
        case = _ar_spider()
        stem = case.edge.edge_id
        ver = case.versions[0].version_id
        ev_joint_p1 = Evidence(
            evidence_id=f"ev:body:{stem}:p1_joint",
            kind="body",
            work_id=case.citing,
            version_id=ver,
            locator=EvidenceLocator(kind="pdf_char_range", page=1, char_start=100, char_end=210),
            quote="We compare two state-of-the-art baseline models, LGESQL [4] and S2SQL [12].",
        )
        ev_target_p6 = Evidence(
            evidence_id=f"ev:body:{stem}:p6_target",
            kind="body",
            work_id=case.citing,
            version_id=ver,
            locator=EvidenceLocator(kind="pdf_char_range", page=6, char_start=300, char_end=390),
            quote="Alone among prior architectures, LGESQL remains one of the state-of-the-art baseline models.",
        )
        ev_target_p1_far = Evidence(
            evidence_id=f"ev:body:{stem}:p1_far",
            kind="body",
            work_id=case.citing,
            version_id=ver,
            locator=EvidenceLocator(kind="pdf_char_range", page=1, char_start=2500, char_end=2590),
            quote="In our ablation, LGESQL is clearly one of the state-of-the-art baseline models.",
        )
        ev_target_p1_overlap = Evidence(
            evidence_id=f"ev:body:{stem}:p1_overlap",
            kind="body",
            work_id=case.citing,
            version_id=ver,
            locator=EvidenceLocator(kind="pdf_char_range", page=1, char_start=115, char_end=147),
            quote=ARSPIDER_PHRASE,
        )
        ev_shared_non_eval = Evidence(
            evidence_id=f"ev:body:{stem}:shared_neutral",
            kind="body",
            work_id=case.citing,
            version_id=ver,
            locator=EvidenceLocator(kind="pdf_char_range", page=4, char_start=50, char_end=120),
            quote="We run LGESQL on the Arabic benchmark split.",
        )
        case.evidence.extend([ev_joint_p1, ev_target_p6, ev_target_p1_far, ev_target_p1_overlap, ev_shared_non_eval])

        joint_claim = case.claim(
            10,
            CitationSemantics(
                object="LGESQL baseline",
                operation="compare",
                purpose="experimental_baseline",
                modification="none",
                evaluation=CitationEvaluation(polarity="positive", target="joint_cited_works", basis=JOINT_BASIS),
            ),
            case.support("p1_joint", "shared_neutral"),
        )
        # 1. Cross-page independent praise (page 6 vs page 1) -> MUST NOT be downgraded even with shared neutral body slice.
        cross_page_claim = case.claim(
            11,
            CitationSemantics(
                object="LGESQL extended backbone",
                operation="adapt",
                purpose="module_or_inference",
                modification="partial_component",
                evaluation=CitationEvaluation(polarity="positive", target="target_work", basis=ARSPIDER_PHRASE),
            ),
            case.support("p6_target", "shared_neutral"),
            l4=dict(evaluation_phrase_verbatim=ARSPIDER_PHRASE, evaluation_subject_alignment="target_only"),
        )
        out_cross = _evaluate((case, joint_claim), (case, cross_page_claim))
        got_cross = _published(out_cross, cross_page_claim)
        self.assertEqual(got_cross.semantics.evaluation.target, "target_work")
        self.assertEqual(got_cross.sentiment, "positive")
        self.assertEqual(_gate_events(got_cross), [])

        # 2. Same page but disjoint span (char [2500, 2590) vs [100, 210)) -> MUST NOT be downgraded.
        disjoint_span_claim = case.claim(
            12,
            CitationSemantics(
                object="LGESQL extended backbone",
                operation="adapt",
                purpose="module_or_inference",
                modification="partial_component",
                evaluation=CitationEvaluation(polarity="positive", target="target_work", basis=ARSPIDER_PHRASE),
            ),
            case.support("p1_far"),
            l4=dict(evaluation_phrase_verbatim=ARSPIDER_PHRASE, evaluation_subject_alignment="target_only"),
        )
        out_disjoint = _evaluate((case, joint_claim), (case, disjoint_span_claim))
        got_disjoint = _published(out_disjoint, disjoint_span_claim)
        self.assertEqual(got_disjoint.semantics.evaluation.target, "target_work")
        self.assertEqual(_gate_events(got_disjoint), [])

        # 3. Same page AND overlapping evaluation span ([115, 147) inside [100, 210)) -> MUST unify to joint_cited_works.
        overlap_claim = case.claim(
            13,
            CitationSemantics(
                object="LGESQL extended backbone",
                operation="adapt",
                purpose="module_or_inference",
                modification="partial_component",
                evaluation=CitationEvaluation(polarity="positive", target="target_work", basis=ARSPIDER_PHRASE),
            ),
            case.support("p1_overlap", "shared_neutral"),
            l4=dict(evaluation_phrase_verbatim=ARSPIDER_PHRASE, evaluation_subject_alignment="target_only"),
        )
        out_overlap = _evaluate((case, joint_claim), (case, overlap_claim))
        got_overlap = _published(out_overlap, overlap_claim)
        self.assertEqual(got_overlap.semantics.evaluation.target, "joint_cited_works")
        self.assertEqual(len(_gate_events(got_overlap)), 1)


class TestGateSwitch(unittest.TestCase):
    def test_the_switch_defaults_on_and_the_archival_policy_turns_it_off(self):
        self.assertIs(PublicationPolicy.model_fields[GATE_FLAG].default, True)
        self.assertIs(PublicationPolicy().enforce_joint_attribution_consistency, True)
        archival = archival_publication_policy(require_l4_for_strong_claims=True)
        self.assertIs(archival.enforce_joint_attribution_consistency, False)
        with self.assertRaises(TypeError):
            archival_publication_policy(enforce_joint_attribution_consistency=True)

    def test_archival_policy_leaves_the_pair_as_adjudicated(self):
        case = _ar_spider()
        result = evaluate(
            [_baseline(case), _extension(case)], case.evidence,
            archival_publication_policy(
                require_l4_for_strong_claims=True, require_independent_honor_source=True, enforce_semantics_projection_consistency=True
            ),
            edges=[case.edge], versions=case.versions,
        )
        self.assertEqual([c.status for c in result.claims], ["published", "published"])
        self.assertEqual([c.semantics.evaluation.target for c in result.claims], ["joint_cited_works", "target_work"])
        self.assertEqual([_gate_events(c) for c in result.claims], [[], []])


class TestGatePersistence(unittest.TestCase):
    def test_restriction_survives_re_evaluation_without_duplicates(self):
        case = _ar_spider()
        claims = [_baseline(case), _extension(case)]
        passes = []
        for _ in range(3):
            result = evaluate(claims, case.evidence, _policy(), edges=[case.edge], versions=case.versions)
            passes.append(result.claims)
            claims = result.claims

        for again in passes[1:]:
            self.assertEqual([c.action for c in again], ["compare", "extend"])
            self.assertEqual([c.semantics.evaluation.target for c in again], ["joint_cited_works", "joint_cited_works"])
            self.assertEqual([len(_gate_events(c)) for c in again], [0, 1])
            self.assertEqual(_gate_events(again[1]), _gate_events(passes[0][1]))

    def test_restricted_claims_replay_unchanged_under_the_archival_policy(self):
        case = _ar_spider()
        gated = evaluate([_baseline(case), _extension(case)], case.evidence, _policy(), edges=[case.edge], versions=case.versions).claims
        replayed = evaluate(gated, case.evidence, archival_publication_policy(require_l4_for_strong_claims=True), edges=[case.edge], versions=case.versions)

        self.assertEqual([c.status for c in replayed.claims], ["published", "published"])
        self.assertEqual([c.semantics.evaluation.target for c in replayed.claims], ["joint_cited_works", "joint_cited_works"])
        self.assertEqual(_gate_events(replayed.claims[1]), _gate_events(gated[1]))


if __name__ == "__main__":
    unittest.main()
