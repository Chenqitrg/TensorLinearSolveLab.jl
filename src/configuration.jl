import AlgorithmConfigLab: config_codecs

config_codecs(::Type{<:AbstractSolve}) = Tuple(
    "TensorLinearSolveLab." * string(nameof(T)) => T
    for T in (LUSolve, LDLTSolve, CholeskySolve, KrylovSolve)
)
