# Stable JSON identities live outside numerical configuration structs.
const CONFIG_REGISTRY = ExperimentLab.ConfigRegistry(
    "TensorLinearSolveLab.LUSolve" => LUSolve,
    "TensorLinearSolveLab.LDLTSolve" => LDLTSolve,
    "TensorLinearSolveLab.CholeskySolve" => CholeskySolve,
    "TensorLinearSolveLab.KrylovSolve" => KrylovSolve,
)

ExperimentLab.config_registry(::Type{<:AbstractSolve}) = CONFIG_REGISTRY
