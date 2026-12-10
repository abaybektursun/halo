import Lean

open Lean Elab Command Meta

namespace HaloUnified.Audit

def allowedAxioms : Array Name := #[``propext, ``Classical.choice, ``Quot.sound]

def checkSpecMatches (pairs : List (Name × Name)) : CommandElabM Unit := do
  let env ← getEnv
  for (proofName, specName) in pairs do
    let some proofInfo := env.find? proofName
      | throwError "SPEC FAIL: proof `{proofName}` not found"
    let some specInfo := env.find? specName
      | throwError "SPEC FAIL: spec `{specName}` not found"
    let ok ← liftTermElabM <|
      Meta.isDefEq proofInfo.type (mkConst specName (specInfo.levelParams.map Level.param))
    unless ok do
      throwError "SPEC FAIL: `{proofName}` type does not definitionally match `{specName}`"
    logInfo m!"SPEC PASS: {proofName} : {specName}"

def auditTheorems (names : List Name) : CommandElabM Unit := do
  let env ← getEnv
  for n in names do
    unless env.contains n do
      throwError "AUDIT FAIL: declaration `{n}` not found in environment"
    let axioms ← liftCoreM <| Lean.collectAxioms n
    let disallowed := axioms.filter fun ax => !allowedAxioms.contains ax
    if !disallowed.isEmpty then
      throwError "AUDIT FAIL: `{n}` uses disallowed axioms: {disallowed.toList} (all: {axioms.toList})"
    let axStr := ", ".intercalate (axioms.toList.map toString)
    logInfo m!"AUDIT PASS: {n} -> [{axStr}]"

end HaloUnified.Audit
