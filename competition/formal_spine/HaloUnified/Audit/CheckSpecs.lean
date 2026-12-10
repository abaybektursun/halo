import HaloUnified
import HaloUnified.Audit.AxiomCheck

open HaloUnified.Audit

namespace HaloUnified.Audit.CheckSpecs

/-! ### 1. Kernel Type-Checking Witness (`example : Spec := Proof`) for All 49 Theorems -/

-- Wave 1 (15 Theorems)
example : HaloUnified.Wave1.Statements.E9.E9_TheoremLP_Spec :=
  HaloUnified.Wave1.Proofs.E9.E9_TheoremLP
example : HaloUnified.Wave1.Statements.E9.E9_NaiveFieldExpectation_Spec :=
  HaloUnified.Wave1.Proofs.E9.E9_NaiveFieldExpectation
example : HaloUnified.Wave1.Statements.E9.E9_NonExactOneForm_Spec :=
  HaloUnified.Wave1.Proofs.E9.E9_NonExactOneForm
example : HaloUnified.Wave1.Statements.E9.E9_ConcreteWitness_Spec :=
  HaloUnified.Wave1.Proofs.E9.E9_ConcreteWitness
example : HaloUnified.Wave1.Statements.H2.H2_NearestGridInhabited_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_NearestGridInhabited
example : HaloUnified.Wave1.Statements.H2.H2_PhaseTransition_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_PhaseTransition
example : HaloUnified.Wave1.Statements.H2.H2_Claim1_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_Claim1
example : HaloUnified.Wave1.Statements.H2.H2_Claim2b_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_Claim2b
example : HaloUnified.Wave1.Statements.H2.H2_Claim3a_Spec :=
  HaloUnified.Wave1.Proofs.H2.H2_Claim3a
example : HaloUnified.Wave1.Statements.G3.G3_Claim5_DoubleBufferingRefutation_Spec :=
  HaloUnified.Wave1.Proofs.G3.G3_Claim5_DoubleBufferingRefutation
example : HaloUnified.Wave1.Statements.G3.G3_Claim1_NonFifoRefutation_Spec :=
  HaloUnified.Wave1.Proofs.G3.G3_Claim1_NonFifoRefutation
example : HaloUnified.Wave1.Statements.G3.G3_Claim7_UnimodalityRefutation_Spec :=
  HaloUnified.Wave1.Proofs.G3.G3_Claim7_UnimodalityRefutation
example : HaloUnified.Wave1.Statements.G3.G3_Claim3_BarrierDecomp_Spec :=
  HaloUnified.Wave1.Proofs.G3.G3_Claim3_BarrierDecomp
example : HaloUnified.Wave1.Statements.B9.B9_H100PromDominance_Spec :=
  HaloUnified.Wave1.Proofs.B9.B9_H100PromDominance
example : HaloUnified.Wave1.Statements.A1.A1_PropB_Sterbenz_Spec :=
  HaloUnified.Wave1.Proofs.A1.A1_PropB_Sterbenz

-- Wave 2 (19 Theorems)
example : HaloUnified.Wave2.Statements.P1.P1_HalvingLemma_Spec :=
  HaloUnified.Wave2.Proofs.P1.P1_HalvingLemma
example : HaloUnified.Wave2.Statements.P1.P1_RunSweepEquiv_Spec :=
  HaloUnified.Wave2.Proofs.P1.P1_RunSweepEquiv
example : HaloUnified.Wave2.Statements.P1.P1_RecordBound_Spec :=
  HaloUnified.Wave2.Proofs.P1.P1_RecordBound
example : HaloUnified.Wave2.Statements.P1.P1_PhaseSplitEquiv_Spec :=
  HaloUnified.Wave2.Proofs.P1.P1_PhaseSplitEquiv
example : HaloUnified.Wave2.Statements.P2.P2_ForwardMonoidIdentities_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_ForwardMonoidIdentities
example : HaloUnified.Wave2.Statements.P2.P2_JSDNonNegativeTwoPass_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_JSDNonNegativeTwoPass
example : HaloUnified.Wave2.Statements.P2.P2_JSDShiftStationarity_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_JSDShiftStationarity
example : HaloUnified.Wave2.Statements.P2.P2_JSDRationalLinearIndependence_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_JSDRationalLinearIndependence
example : HaloUnified.Wave2.Statements.P2.P2_PilotIdentity_Spec :=
  HaloUnified.Wave2.Proofs.P2.P2_PilotIdentity
example : HaloUnified.Wave2.Statements.P3.P3_ProfileConstants_Spec :=
  HaloUnified.Wave2.Proofs.P3.P3_ProfileConstants
example : HaloUnified.Wave2.Statements.P3.P3_Lemma1_OneBlock_Spec :=
  HaloUnified.Wave2.Proofs.P3.P3_Lemma1_OneBlock
example : HaloUnified.Wave2.Statements.P3.P3_Thm2_ChainBound_Spec :=
  HaloUnified.Wave2.Proofs.P3.P3_Thm2_ChainBound
example : HaloUnified.Wave2.Statements.P3.P3_LemmaT_PromotedIndex_Spec :=
  HaloUnified.Wave2.Proofs.P3.P3_LemmaT_PromotedIndex
example : HaloUnified.Wave2.Statements.P4.P4_KKTGlobalOptimality_Spec :=
  HaloUnified.Wave2.Proofs.P4.P4_KKTGlobalOptimality
example : HaloUnified.Wave2.Statements.P4.P4_StandardStallAndHorizon_Spec :=
  HaloUnified.Wave2.Proofs.P4.P4_StandardStallAndHorizon
example : HaloUnified.Wave2.Statements.P4.P4_CentredQuadraticFloor_Spec :=
  HaloUnified.Wave2.Proofs.P4.P4_CentredQuadraticFloor
example : HaloUnified.Wave2.Statements.P5.P5_HiLoImpossibility_Spec :=
  HaloUnified.Wave2.Proofs.P5.P5_HiLoImpossibility
example : HaloUnified.Wave2.Statements.P5.P5_SterbenzExact_Spec :=
  HaloUnified.Wave2.Proofs.P5.P5_SterbenzExact
example : HaloUnified.Wave2.Statements.P5.P5_PropB_TightBound_Spec :=
  HaloUnified.Wave2.Proofs.P5.P5_PropB_TightBound

-- Wave 3 (15 Theorems)
example : HaloUnified.Wave3.Statements.Q1.Q1_BlockScaleRoundingClassification_Spec :=
  HaloUnified.Wave3.Proofs.Q1.Q1_BlockScaleRoundingClassification
example : HaloUnified.Wave3.Statements.Q1.Q1_VoronoiMidpointTieFlip_Spec :=
  HaloUnified.Wave3.Proofs.Q1.Q1_VoronoiMidpointTieFlip
example : HaloUnified.Wave3.Statements.Q1.Q1_ThinBilinearContractionOptimality_Spec :=
  HaloUnified.Wave3.Proofs.Q1.Q1_ThinBilinearContractionOptimality
example : HaloUnified.Wave3.Statements.Q2.Q2_GatedReweightingPotential_Spec :=
  HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential
example : HaloUnified.Wave3.Statements.Q2.Q2_CovarianceGateReversal_Spec :=
  HaloUnified.Wave3.Proofs.Q2.Q2_CovarianceGateReversal
example : HaloUnified.Wave3.Statements.Q2.Q2_TruncationFrontierAndGuardImpossibility_Spec :=
  HaloUnified.Wave3.Proofs.Q2.Q2_TruncationFrontierAndGuardImpossibility
example : HaloUnified.Wave3.Statements.Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition_Spec :=
  HaloUnified.Wave3.Proofs.Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition
example : HaloUnified.Wave3.Statements.Q3.Q3_UniformShrinkageImpossibility_Spec :=
  HaloUnified.Wave3.Proofs.Q3.Q3_UniformShrinkageImpossibility
example : HaloUnified.Wave3.Statements.Q3.Q3_RadixFutureLeakageBias_Spec :=
  HaloUnified.Wave3.Proofs.Q3.Q3_RadixFutureLeakageBias
example : HaloUnified.Wave3.Statements.Q4.Q4_UniversalTwoRoundFDivergence_Spec :=
  HaloUnified.Wave3.Proofs.Q4.Q4_UniversalTwoRoundFDivergence
example : HaloUnified.Wave3.Statements.Q4.Q4_AbelsonAndMultiRoundRankLowerBound_Spec :=
  HaloUnified.Wave3.Proofs.Q4.Q4_AbelsonAndMultiRoundRankLowerBound
example : HaloUnified.Wave3.Statements.Q4.Q4_PointwiseRankFourAndStackedSeparation_Spec :=
  HaloUnified.Wave3.Proofs.Q4.Q4_PointwiseRankFourAndStackedSeparation
example : HaloUnified.Wave3.Statements.Q5.Q5_OptimalCenteredShiftRatio_Spec :=
  HaloUnified.Wave3.Proofs.Q5.Q5_OptimalCenteredShiftRatio
example : HaloUnified.Wave3.Statements.Q5.Q5_CommutantLowerBound_Spec :=
  HaloUnified.Wave3.Proofs.Q5.Q5_CommutantLowerBound
example : HaloUnified.Wave3.Statements.Q5.Q5_GramPerturbationAndCertifiability_Spec :=
  HaloUnified.Wave3.Proofs.Q5.Q5_GramPerturbationAndCertifiability

/-! ### 2. Automated `Meta.isDefEq` Spec Audit + `Lean.collectAxioms` Whitelist Audit (49/49) -/

def allTheoremPairs : List (Lean.Name × Lean.Name) := [
  -- Wave 1 (15)
  (``HaloUnified.Wave1.Proofs.E9.E9_TheoremLP,                        ``HaloUnified.Wave1.Statements.E9.E9_TheoremLP_Spec),
  (``HaloUnified.Wave1.Proofs.E9.E9_NaiveFieldExpectation,            ``HaloUnified.Wave1.Statements.E9.E9_NaiveFieldExpectation_Spec),
  (``HaloUnified.Wave1.Proofs.E9.E9_NonExactOneForm,                  ``HaloUnified.Wave1.Statements.E9.E9_NonExactOneForm_Spec),
  (``HaloUnified.Wave1.Proofs.E9.E9_ConcreteWitness,                  ``HaloUnified.Wave1.Statements.E9.E9_ConcreteWitness_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_NearestGridInhabited,             ``HaloUnified.Wave1.Statements.H2.H2_NearestGridInhabited_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_PhaseTransition,                  ``HaloUnified.Wave1.Statements.H2.H2_PhaseTransition_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_Claim1,                           ``HaloUnified.Wave1.Statements.H2.H2_Claim1_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_Claim2b,                          ``HaloUnified.Wave1.Statements.H2.H2_Claim2b_Spec),
  (``HaloUnified.Wave1.Proofs.H2.H2_Claim3a,                          ``HaloUnified.Wave1.Statements.H2.H2_Claim3a_Spec),
  (``HaloUnified.Wave1.Proofs.G3.G3_Claim5_DoubleBufferingRefutation, ``HaloUnified.Wave1.Statements.G3.G3_Claim5_DoubleBufferingRefutation_Spec),
  (``HaloUnified.Wave1.Proofs.G3.G3_Claim1_NonFifoRefutation,         ``HaloUnified.Wave1.Statements.G3.G3_Claim1_NonFifoRefutation_Spec),
  (``HaloUnified.Wave1.Proofs.G3.G3_Claim7_UnimodalityRefutation,     ``HaloUnified.Wave1.Statements.G3.G3_Claim7_UnimodalityRefutation_Spec),
  (``HaloUnified.Wave1.Proofs.G3.G3_Claim3_BarrierDecomp,             ``HaloUnified.Wave1.Statements.G3.G3_Claim3_BarrierDecomp_Spec),
  (``HaloUnified.Wave1.Proofs.B9.B9_H100PromDominance,                ``HaloUnified.Wave1.Statements.B9.B9_H100PromDominance_Spec),
  (``HaloUnified.Wave1.Proofs.A1.A1_PropB_Sterbenz,                   ``HaloUnified.Wave1.Statements.A1.A1_PropB_Sterbenz_Spec),
  -- Wave 2 (19)
  (``HaloUnified.Wave2.Proofs.P1.P1_HalvingLemma,                     ``HaloUnified.Wave2.Statements.P1.P1_HalvingLemma_Spec),
  (``HaloUnified.Wave2.Proofs.P1.P1_RunSweepEquiv,                    ``HaloUnified.Wave2.Statements.P1.P1_RunSweepEquiv_Spec),
  (``HaloUnified.Wave2.Proofs.P1.P1_RecordBound,                      ``HaloUnified.Wave2.Statements.P1.P1_RecordBound_Spec),
  (``HaloUnified.Wave2.Proofs.P1.P1_PhaseSplitEquiv,                  ``HaloUnified.Wave2.Statements.P1.P1_PhaseSplitEquiv_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_ForwardMonoidIdentities,          ``HaloUnified.Wave2.Statements.P2.P2_ForwardMonoidIdentities_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_JSDNonNegativeTwoPass,            ``HaloUnified.Wave2.Statements.P2.P2_JSDNonNegativeTwoPass_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_JSDShiftStationarity,             ``HaloUnified.Wave2.Statements.P2.P2_JSDShiftStationarity_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_JSDRationalLinearIndependence,    ``HaloUnified.Wave2.Statements.P2.P2_JSDRationalLinearIndependence_Spec),
  (``HaloUnified.Wave2.Proofs.P2.P2_PilotIdentity,                    ``HaloUnified.Wave2.Statements.P2.P2_PilotIdentity_Spec),
  (``HaloUnified.Wave2.Proofs.P3.P3_ProfileConstants,                 ``HaloUnified.Wave2.Statements.P3.P3_ProfileConstants_Spec),
  (``HaloUnified.Wave2.Proofs.P3.P3_Lemma1_OneBlock,                  ``HaloUnified.Wave2.Statements.P3.P3_Lemma1_OneBlock_Spec),
  (``HaloUnified.Wave2.Proofs.P3.P3_Thm2_ChainBound,                  ``HaloUnified.Wave2.Statements.P3.P3_Thm2_ChainBound_Spec),
  (``HaloUnified.Wave2.Proofs.P3.P3_LemmaT_PromotedIndex,             ``HaloUnified.Wave2.Statements.P3.P3_LemmaT_PromotedIndex_Spec),
  (``HaloUnified.Wave2.Proofs.P4.P4_KKTGlobalOptimality,              ``HaloUnified.Wave2.Statements.P4.P4_KKTGlobalOptimality_Spec),
  (``HaloUnified.Wave2.Proofs.P4.P4_StandardStallAndHorizon,          ``HaloUnified.Wave2.Statements.P4.P4_StandardStallAndHorizon_Spec),
  (``HaloUnified.Wave2.Proofs.P4.P4_CentredQuadraticFloor,            ``HaloUnified.Wave2.Statements.P4.P4_CentredQuadraticFloor_Spec),
  (``HaloUnified.Wave2.Proofs.P5.P5_HiLoImpossibility,                ``HaloUnified.Wave2.Statements.P5.P5_HiLoImpossibility_Spec),
  (``HaloUnified.Wave2.Proofs.P5.P5_SterbenzExact,                    ``HaloUnified.Wave2.Statements.P5.P5_SterbenzExact_Spec),
  (``HaloUnified.Wave2.Proofs.P5.P5_PropB_TightBound,                 ``HaloUnified.Wave2.Statements.P5.P5_PropB_TightBound_Spec),
  -- Wave 3 (15)
  (``HaloUnified.Wave3.Proofs.Q1.Q1_BlockScaleRoundingClassification,            ``HaloUnified.Wave3.Statements.Q1.Q1_BlockScaleRoundingClassification_Spec),
  (``HaloUnified.Wave3.Proofs.Q1.Q1_VoronoiMidpointTieFlip,                      ``HaloUnified.Wave3.Statements.Q1.Q1_VoronoiMidpointTieFlip_Spec),
  (``HaloUnified.Wave3.Proofs.Q1.Q1_ThinBilinearContractionOptimality,           ``HaloUnified.Wave3.Statements.Q1.Q1_ThinBilinearContractionOptimality_Spec),
  (``HaloUnified.Wave3.Proofs.Q2.Q2_GatedReweightingPotential,                   ``HaloUnified.Wave3.Statements.Q2.Q2_GatedReweightingPotential_Spec),
  (``HaloUnified.Wave3.Proofs.Q2.Q2_CovarianceGateReversal,                      ``HaloUnified.Wave3.Statements.Q2.Q2_CovarianceGateReversal_Spec),
  (``HaloUnified.Wave3.Proofs.Q2.Q2_TruncationFrontierAndGuardImpossibility,     ``HaloUnified.Wave3.Statements.Q2.Q2_TruncationFrontierAndGuardImpossibility_Spec),
  (``HaloUnified.Wave3.Proofs.Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition,   ``HaloUnified.Wave3.Statements.Q3.Q3_BLUPExactUnbiasednessAndRiskDecomposition_Spec),
  (``HaloUnified.Wave3.Proofs.Q3.Q3_UniformShrinkageImpossibility,               ``HaloUnified.Wave3.Statements.Q3.Q3_UniformShrinkageImpossibility_Spec),
  (``HaloUnified.Wave3.Proofs.Q3.Q3_RadixFutureLeakageBias,                      ``HaloUnified.Wave3.Statements.Q3.Q3_RadixFutureLeakageBias_Spec),
  (``HaloUnified.Wave3.Proofs.Q4.Q4_UniversalTwoRoundFDivergence,                ``HaloUnified.Wave3.Statements.Q4.Q4_UniversalTwoRoundFDivergence_Spec),
  (``HaloUnified.Wave3.Proofs.Q4.Q4_AbelsonAndMultiRoundRankLowerBound,          ``HaloUnified.Wave3.Statements.Q4.Q4_AbelsonAndMultiRoundRankLowerBound_Spec),
  (``HaloUnified.Wave3.Proofs.Q4.Q4_PointwiseRankFourAndStackedSeparation,       ``HaloUnified.Wave3.Statements.Q4.Q4_PointwiseRankFourAndStackedSeparation_Spec),
  (``HaloUnified.Wave3.Proofs.Q5.Q5_OptimalCenteredShiftRatio,                   ``HaloUnified.Wave3.Statements.Q5.Q5_OptimalCenteredShiftRatio_Spec),
  (``HaloUnified.Wave3.Proofs.Q5.Q5_CommutantLowerBound,                         ``HaloUnified.Wave3.Statements.Q5.Q5_CommutantLowerBound_Spec),
  (``HaloUnified.Wave3.Proofs.Q5.Q5_GramPerturbationAndCertifiability,           ``HaloUnified.Wave3.Statements.Q5.Q5_GramPerturbationAndCertifiability_Spec)
]

#eval checkSpecMatches allTheoremPairs
#eval auditTheorems (allTheoremPairs.map Prod.fst)

end HaloUnified.Audit.CheckSpecs
