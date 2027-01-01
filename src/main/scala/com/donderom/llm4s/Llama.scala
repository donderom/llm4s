package com.donderom.llm4s

import fr.hammons.slinc.types.*
import fr.hammons.slinc.{CUnion, FSet, Ptr, Struct, Transform}

object Llama:
  val nullToken = -1

  type Pos = CInt
  type Token = CInt
  type SeqId = CInt

  type Vocab = Ptr[Any]
  type Model = Ptr[Any]
  type Ctx = Ptr[Any]
  type Sampler = Ptr[Any]
  type Memory = Ptr[Any]
  type BatchExt = Ptr[Any]

  type LoraAdapter = Ptr[Any]

  enum VocabType:
    case NONE, SPM, BPE, WPM, UGM, RWKV, PLAMO2, TEST, PLAMO3

  given Transform[VocabType, CInt](VocabType.fromOrdinal, _.ordinal)

  enum RopeType(val code: CInt):
    case NONE extends RopeType(-1)
    case NORM extends RopeType(0)
    case NEOX extends RopeType(2)
    case MROPE extends RopeType(8)
    case VISION extends RopeType(24)
    case IMROPE extends RopeType(40)

  given Transform[RopeType, CInt](
    _ match
      case RopeType.NONE.code   => RopeType.NONE
      case RopeType.NORM.code   => RopeType.NORM
      case RopeType.NEOX.code   => RopeType.NEOX
      case RopeType.MROPE.code  => RopeType.MROPE
      case RopeType.IMROPE.code => RopeType.IMROPE
      case RopeType.VISION.code => RopeType.VISION
    ,
    _.code
  )

  enum TokenAttr(val code: CInt):
    case UNDEFINED extends TokenAttr(0)
    case UNKNOWN extends TokenAttr(1 << 0)
    case UNUSED extends TokenAttr(1 << 1)
    case NORMAL extends TokenAttr(1 << 2)
    case CONTROL extends TokenAttr(1 << 3)
    case USER_DEFINED extends TokenAttr(1 << 4)
    case BYTE extends TokenAttr(1 << 5)
    case NORMALIZED extends TokenAttr(1 << 6)
    case LSTRIP extends TokenAttr(1 << 7)
    case RSTRIP extends TokenAttr(1 << 8)
    case SINGLE_WORD extends TokenAttr(1 << 9)

  given Transform[TokenAttr, CInt](
    _ match
      case TokenAttr.UNDEFINED.code    => TokenAttr.UNDEFINED
      case TokenAttr.UNKNOWN.code      => TokenAttr.UNKNOWN
      case TokenAttr.UNUSED.code       => TokenAttr.UNUSED
      case TokenAttr.NORMAL.code       => TokenAttr.NORMAL
      case TokenAttr.CONTROL.code      => TokenAttr.CONTROL
      case TokenAttr.USER_DEFINED.code => TokenAttr.USER_DEFINED
      case TokenAttr.BYTE.code         => TokenAttr.BYTE
      case TokenAttr.NORMALIZED.code   => TokenAttr.NORMALIZED
      case TokenAttr.LSTRIP.code       => TokenAttr.LSTRIP
      case TokenAttr.RSTRIP.code       => TokenAttr.RSTRIP
      case TokenAttr.SINGLE_WORD.code  => TokenAttr.SINGLE_WORD
    ,
    _.code
  )

  enum Ftype(val code: CInt):
    case ALL_F32 extends Ftype(0)
    case MOSTLY_F16 extends Ftype(1)
    case MOSTLY_Q4_0 extends Ftype(2)
    case MOSTLY_Q4_1 extends Ftype(3)
    case MOSTLY_Q8_0 extends Ftype(7)
    case MOSTLY_Q5_0 extends Ftype(8)
    case MOSTLY_Q5_1 extends Ftype(9)
    case MOSTLY_Q2_K extends Ftype(10)
    case MOSTLY_Q3_K_S extends Ftype(11)
    case MOSTLY_Q3_K_M extends Ftype(12)
    case MOSTLY_Q3_K_L extends Ftype(13)
    case MOSTLY_Q4_K_S extends Ftype(14)
    case MOSTLY_Q4_K_M extends Ftype(15)
    case MOSTLY_Q5_K_S extends Ftype(16)
    case MOSTLY_Q5_K_M extends Ftype(17)
    case MOSTLY_Q6_K extends Ftype(18)
    case MOSTLY_IQ2_XXS extends Ftype(19)
    case MOSTLY_IQ2_XS extends Ftype(20)
    case MOSTLY_Q2_K_S extends Ftype(21)
    case MOSTLY_IQ3_XS extends Ftype(22)
    case MOSTLY_IQ3_XXS extends Ftype(23)
    case MOSTLY_IQ1_S extends Ftype(24)
    case MOSTLY_IQ4_NL extends Ftype(25)
    case MOSTLY_IQ3_S extends Ftype(26)
    case MOSTLY_IQ3_M extends Ftype(27)
    case MOSTLY_IQ2_S extends Ftype(28)
    case MOSTLY_IQ2_M extends Ftype(29)
    case MOSTLY_IQ4_XS extends Ftype(30)
    case MOSTLY_IQ1_M extends Ftype(31)
    case MOSTLY_BF16 extends Ftype(32)
    case MOSTLY_TQ1_0 extends Ftype(36)
    case MOSTLY_TQ2_0 extends Ftype(37)
    case MOSTLY_MXFP4_MOE extends Ftype(38)
    case MOSTLY_NVFP4 extends Ftype(39)
    case MOSTLY_Q1_0 extends Ftype(40)
    case MOSTLY_Q2_0 extends Ftype(41)
    case MOSTLY_F8_E4M3 extends Ftype(42)
    case MOSTLY_PTQ1_0 extends Ftype(143)
    case GUESSED extends Ftype(1024)

  given Transform[Ftype, CInt](
    _ match
      case Ftype.ALL_F32.code          => Ftype.ALL_F32
      case Ftype.MOSTLY_F16.code       => Ftype.MOSTLY_F16
      case Ftype.MOSTLY_Q4_0.code      => Ftype.MOSTLY_Q4_0
      case Ftype.MOSTLY_Q4_1.code      => Ftype.MOSTLY_Q4_1
      case Ftype.MOSTLY_Q8_0.code      => Ftype.MOSTLY_Q8_0
      case Ftype.MOSTLY_Q5_0.code      => Ftype.MOSTLY_Q5_0
      case Ftype.MOSTLY_Q5_1.code      => Ftype.MOSTLY_Q5_1
      case Ftype.MOSTLY_Q2_K.code      => Ftype.MOSTLY_Q2_K
      case Ftype.MOSTLY_Q3_K_S.code    => Ftype.MOSTLY_Q3_K_S
      case Ftype.MOSTLY_Q3_K_M.code    => Ftype.MOSTLY_Q3_K_M
      case Ftype.MOSTLY_Q3_K_L.code    => Ftype.MOSTLY_Q3_K_L
      case Ftype.MOSTLY_Q4_K_S.code    => Ftype.MOSTLY_Q3_K_S
      case Ftype.MOSTLY_Q4_K_M.code    => Ftype.MOSTLY_Q4_K_M
      case Ftype.MOSTLY_Q5_K_S.code    => Ftype.MOSTLY_Q5_K_S
      case Ftype.MOSTLY_Q5_K_M.code    => Ftype.MOSTLY_Q5_K_M
      case Ftype.MOSTLY_Q6_K.code      => Ftype.MOSTLY_Q6_K
      case Ftype.MOSTLY_IQ2_XXS.code   => Ftype.MOSTLY_IQ2_XXS
      case Ftype.MOSTLY_IQ2_XS.code    => Ftype.MOSTLY_IQ2_XS
      case Ftype.MOSTLY_Q2_K_S.code    => Ftype.MOSTLY_Q2_K_S
      case Ftype.MOSTLY_IQ3_XS.code    => Ftype.MOSTLY_IQ3_XS
      case Ftype.MOSTLY_IQ3_XXS.code   => Ftype.MOSTLY_IQ3_XXS
      case Ftype.MOSTLY_IQ1_S.code     => Ftype.MOSTLY_IQ1_S
      case Ftype.MOSTLY_IQ4_NL.code    => Ftype.MOSTLY_IQ4_NL
      case Ftype.MOSTLY_IQ3_S.code     => Ftype.MOSTLY_IQ3_S
      case Ftype.MOSTLY_IQ3_M.code     => Ftype.MOSTLY_IQ3_M
      case Ftype.MOSTLY_IQ2_S.code     => Ftype.MOSTLY_IQ2_S
      case Ftype.MOSTLY_IQ2_M.code     => Ftype.MOSTLY_IQ2_M
      case Ftype.MOSTLY_IQ4_XS.code    => Ftype.MOSTLY_IQ4_XS
      case Ftype.MOSTLY_IQ1_M.code     => Ftype.MOSTLY_IQ1_M
      case Ftype.MOSTLY_BF16.code      => Ftype.MOSTLY_BF16
      case Ftype.MOSTLY_TQ1_0.code     => Ftype.MOSTLY_TQ1_0
      case Ftype.MOSTLY_TQ2_0.code     => Ftype.MOSTLY_TQ2_0
      case Ftype.MOSTLY_MXFP4_MOE.code => Ftype.MOSTLY_MXFP4_MOE
      case Ftype.MOSTLY_NVFP4.code     => Ftype.MOSTLY_NVFP4
      case Ftype.MOSTLY_Q1_0.code      => Ftype.MOSTLY_Q1_0
      case Ftype.MOSTLY_Q2_0.code      => Ftype.MOSTLY_Q2_0
      case Ftype.MOSTLY_F8_E4M3.code   => Ftype.MOSTLY_F8_E4M3
      case Ftype.MOSTLY_PTQ1_0.code    => Ftype.MOSTLY_PTQ1_0
      case Ftype.GUESSED.code          => Ftype.GUESSED
    ,
    _.code
  )

  enum RopeScalingType(val code: CInt):
    case UNSPECIFIED extends RopeScalingType(-1)
    case NONE extends RopeScalingType(0)
    case LINEAR extends RopeScalingType(1)
    case YARN extends RopeScalingType(2)
    case LONGROPE extends RopeScalingType(3)
    case MAX_VALUE extends RopeScalingType(3)

  given Transform[RopeScalingType, CInt](
    _ match
      case RopeScalingType.NONE.code     => RopeScalingType.NONE
      case RopeScalingType.LINEAR.code   => RopeScalingType.LINEAR
      case RopeScalingType.YARN.code     => RopeScalingType.YARN
      case RopeScalingType.LONGROPE.code => RopeScalingType.LONGROPE
      case _                             => RopeScalingType.UNSPECIFIED
    ,
    _.code
  )

  enum PoolingType(val code: CInt):
    case UNSPECIFIED extends PoolingType(-1)
    case NONE extends PoolingType(0)
    case MEAN extends PoolingType(1)
    case CLS extends PoolingType(2)
    case LAST extends PoolingType(3)
    case RANK extends PoolingType(4)

  given Transform[PoolingType, CInt](
    _ match
      case PoolingType.NONE.code => PoolingType.NONE
      case PoolingType.MEAN.code => PoolingType.MEAN
      case PoolingType.CLS.code  => PoolingType.CLS
      case PoolingType.LAST.code => PoolingType.LAST
      case PoolingType.RANK.code => PoolingType.RANK
      case _                     => PoolingType.UNSPECIFIED
    ,
    _.code
  )

  enum AttentionType(val code: CInt):
    case UNSPECIFIED extends AttentionType(-1)
    case CAUSAL extends AttentionType(0)
    case NON_CAUSAL extends AttentionType(1)

  given Transform[AttentionType, CInt](
    _ match
      case AttentionType.UNSPECIFIED.code => AttentionType.UNSPECIFIED
      case AttentionType.CAUSAL.code      => AttentionType.CAUSAL
      case AttentionType.NON_CAUSAL.code  => AttentionType.NON_CAUSAL
    ,
    _.code
  )

  enum FlashAttentionType(val code: CInt):
    case AUTO extends FlashAttentionType(-1)
    case DISABLED extends FlashAttentionType(0)
    case ENABLED extends FlashAttentionType(1)

  given Transform[FlashAttentionType, CInt](
    _ match
      case FlashAttentionType.AUTO.code     => FlashAttentionType.AUTO
      case FlashAttentionType.DISABLED.code => FlashAttentionType.DISABLED
      case FlashAttentionType.ENABLED.code  => FlashAttentionType.ENABLED
    ,
    _.code
  )

  enum SplitMode:
    case NONE, LAYER, ROW, TENSOR

  given Transform[SplitMode, CInt](SplitMode.fromOrdinal, _.ordinal)

  enum LoadMode(val code: CInt):
    case AUTO extends LoadMode(-1)
    case NONE extends LoadMode(0)
    case MMAP extends LoadMode(1)
    case MLOCK extends LoadMode(2)
    case MMAP_MLOCK extends LoadMode(3)
    case DIRECT_TO extends LoadMode(4)

  given Transform[LoadMode, CInt](
    _ match
      case LoadMode.AUTO.code       => LoadMode.AUTO
      case LoadMode.NONE.code       => LoadMode.NONE
      case LoadMode.MMAP.code       => LoadMode.MMAP
      case LoadMode.MLOCK.code      => LoadMode.MLOCK
      case LoadMode.MMAP_MLOCK.code => LoadMode.MMAP_MLOCK
      case LoadMode.DIRECT_TO.code  => LoadMode.DIRECT_TO
    ,
    _.code
  )

  enum LazyMode:
    case OFF, AUTO, ON

  given Transform[LazyMode, CInt](LazyMode.fromOrdinal, _.ordinal)

  enum ContextType:
    case DEFAULT, MTP

  given Transform[ContextType, CInt](ContextType.fromOrdinal, _.ordinal)

  enum DflashVariant(val code: CInt):
    case NONE extends DflashVariant(-1)
    case DFLASH extends DflashVariant(0)
    case DFLASH2 extends DflashVariant(1)
    case DSPARK extends DflashVariant(2)
    case LILICORR extends DflashVariant(3)

  given Transform[DflashVariant, CInt](
    _ match
      case DflashVariant.NONE.code     => DflashVariant.NONE
      case DflashVariant.DFLASH.code   => DflashVariant.DFLASH
      case DflashVariant.DFLASH2.code  => DflashVariant.DFLASH2
      case DflashVariant.DSPARK.code   => DflashVariant.DSPARK
      case DflashVariant.LILICORR.code => DflashVariant.LILICORR
    ,
    _.code
  )

  final case class TokenData(id: Token, logit: CFloat, p: CFloat) derives Struct

  final case class TokenDataArray(
      // NOTE: this pointer can be modified by the samplers
      data: Ptr[TokenData],
      size: SizeT,
      selected: CInt, // this is the index in the data array (i.e. not the token id)
      sorted: CBool
  ) derives Struct

  // Input data for llama_encode/llama_decode
  // A llama_batch object can contain input about one or many sequences
  // The provided arrays (i.e. token, embd, pos, etc.) must have size of n_tokens
  //
  // - token  : the token ids of the input (used when embd is NULL)
  // - embd   : token embeddings (i.e. float vector of size n_embd) (used when token is NULL)
  // - pos    : the positions of the respective token in the sequence
  //            (if set to NULL, the token position will be tracked automatically by llama_encode/llama_decode)
  // - seq_id : the sequence to which the respective token belongs
  //            (if set to NULL, the sequence ID will be assumed to be 0)
  // - logits : if zero, the logits (and/or the embeddings) for the respective token will not be output
  //            (if set to NULL:
  //               - if embeddings: all tokens are output
  //               - if not:        only the last token is output
  //            )
  final case class Batch(
      n_tokens: CInt,
      token: Ptr[Token],
      embd: Ptr[CFloat],
      pos: Ptr[Pos],
      n_seq_id: Ptr[CInt],
      seq_id: Ptr[Ptr[SeqId]],
      logits: Ptr[CInt]
  ) derives Struct

  enum ModelKvOverrideType:
    case INT, FLOAT, BOOL, STR

  given Transform[ModelKvOverrideType, CInt](
    ModelKvOverrideType.fromOrdinal,
    _.ordinal
  )

  final case class ModelKvOverride(
      tag: ModelKvOverrideType,
      key: CChar,
      value: CUnion[(CInt, CDouble, CBool, CChar)]
  ) derives Struct

  enum ModelMetaKey:
    case SAMPLING_SEQUENCE,
      SAMPLING_TOP_K,
      SAMPLING_TOP_P,
      SAMPLING_MIN_P,
      SAMPLING_XTC_PROBABILITY,
      SAMPLING_XTC_THRESHOLD,
      SAMPLING_TEMP,
      SAMPLING_PENALTY_LAST_N,
      SAMPLING_PENALTY_REPEAT,
      SAMPLING_MIROSTAT,
      SAMPLING_MIROSTAT_TAU,
      SAMPLING_MIROSTAT_ETA

  given Transform[ModelMetaKey, CInt](
    ModelMetaKey.fromOrdinal,
    _.ordinal
  )

  enum ProcessType:
    case ENCODE, DECODE

  given Transform[ProcessType, CInt](ProcessType.fromOrdinal, _.ordinal)

  final case class ModelParams(
      // NULL-terminated list of devices to use for offloading (if NULL, all available devices are used)
      devices: Ptr[Any],

      // NULL-terminated list of buffer types to use for tensors that match a pattern
      tensor_buft_overrides: Ptr[Any],

      // number of layers to store in VRAM
      n_gpu_layers: CInt,
      split_mode: SplitMode, // how to split the model across multiple GPUs
      load_mode: LoadMode, // how to load the model

      lazy_mode: LazyMode, // on-demand reading of tensors marked by the arch

      // the GPU that is used for the entire model when split_mode is LLAMA_SPLIT_MODE_NONE
      main_gpu: CInt,

      // proportion of the model (layers or rows) to offload to each GPU, size: llama_max_devices()
      tensor_split: Ptr[CFloat],

      // Callbacks are not supported yet
      progress_callback: Ptr[(CFloat, Any) => CBool],
      progress_callback_user_data: Ptr[Unit],

      // override key-value pairs of the model meta data
      kv_overrides: Ptr[ModelKvOverride],

      // Keep the booleans together to avoid misalignment during copy-by-value
      vocab_only: CBool, // only load the vocabulary, no weights
      check_tensors: CBool, // validate model tensor data
      use_extra_bufts: CBool, // use extra buffer types (used for weight repacking)
      no_host: CBool, // bypass host buffer allowing extra buffers to be used
      no_alloc: CBool, // only load metadata and simulate memory allocations
      load_mtp: CBool // whether to load MTP layers
  ) derives Struct

  final case class SamplerSeqConfig(
      seq_id: SeqId,
      sampler: Sampler
  ) derives Struct

  enum GgmlType(val code: CInt):
    case F32 extends GgmlType(0)
    case F16 extends GgmlType(1)
    case Q4_0 extends GgmlType(2)
    case Q4_1 extends GgmlType(3)
    case Q5_0 extends GgmlType(6)
    case Q5_1 extends GgmlType(7)
    case Q8_0 extends GgmlType(8)
    case Q8_1 extends GgmlType(9)
    case Q2_K extends GgmlType(10)
    case Q3_K extends GgmlType(11)
    case Q4_K extends GgmlType(12)
    case Q5_K extends GgmlType(13)
    case Q6_K extends GgmlType(14)
    case Q8_K extends GgmlType(15)
    case IQ2_XXS extends GgmlType(16)
    case IQ2_XS extends GgmlType(17)
    case IQ3_XXS extends GgmlType(18)
    case IQ1_S extends GgmlType(19)
    case IQ4_NL extends GgmlType(20)
    case IQ3_S extends GgmlType(21)
    case IQ2_S extends GgmlType(22)
    case IQ4_XS extends GgmlType(23)
    case I8 extends GgmlType(24)
    case I16 extends GgmlType(25)
    case I32 extends GgmlType(26)
    case I64 extends GgmlType(27)
    case F64 extends GgmlType(28)
    case IQ1_M extends GgmlType(29)
    case BF16 extends GgmlType(30)
    case TQ1_0 extends GgmlType(34)
    case TQ2_0 extends GgmlType(35)
    case MXFP4 extends GgmlType(39)
    case NVFP4 extends GgmlType(40)
    case Q1_0 extends GgmlType(41)
    case Q2_0 extends GgmlType(42)
    case F8_E4M3 extends GgmlType(43)
    case COUNT extends GgmlType(44)

  given Transform[GgmlType, CInt](
    _ match
      case GgmlType.F32.code     => GgmlType.F32
      case GgmlType.F16.code     => GgmlType.F16
      case GgmlType.Q4_0.code    => GgmlType.Q4_0
      case GgmlType.Q4_1.code    => GgmlType.Q4_1
      case GgmlType.Q5_0.code    => GgmlType.Q5_0
      case GgmlType.Q5_1.code    => GgmlType.Q5_1
      case GgmlType.Q8_0.code    => GgmlType.Q8_0
      case GgmlType.Q8_1.code    => GgmlType.Q8_1
      case GgmlType.Q2_K.code    => GgmlType.Q2_K
      case GgmlType.Q3_K.code    => GgmlType.Q3_K
      case GgmlType.Q4_K.code    => GgmlType.Q4_K
      case GgmlType.Q5_K.code    => GgmlType.Q5_K
      case GgmlType.Q6_K.code    => GgmlType.Q6_K
      case GgmlType.Q8_K.code    => GgmlType.Q8_K
      case GgmlType.IQ2_XXS.code => GgmlType.IQ2_XXS
      case GgmlType.IQ2_XS.code  => GgmlType.IQ2_XS
      case GgmlType.IQ3_XXS.code => GgmlType.IQ3_XXS
      case GgmlType.IQ1_S.code   => GgmlType.IQ1_S
      case GgmlType.IQ4_NL.code  => GgmlType.IQ4_NL
      case GgmlType.IQ3_S.code   => GgmlType.IQ3_S
      case GgmlType.IQ2_S.code   => GgmlType.IQ2_S
      case GgmlType.IQ4_XS.code  => GgmlType.IQ4_XS
      case GgmlType.I8.code      => GgmlType.I8
      case GgmlType.I16.code     => GgmlType.I16
      case GgmlType.I32.code     => GgmlType.I32
      case GgmlType.I64.code     => GgmlType.I64
      case GgmlType.F64.code     => GgmlType.F64
      case GgmlType.IQ1_M.code   => GgmlType.IQ1_M
      case GgmlType.BF16.code    => GgmlType.BF16
      case GgmlType.TQ1_0.code   => GgmlType.TQ1_0
      case GgmlType.TQ2_0.code   => GgmlType.TQ2_0
      case GgmlType.MXFP4.code   => GgmlType.MXFP4
      case GgmlType.NVFP4.code   => GgmlType.NVFP4
      case GgmlType.Q1_0.code    => GgmlType.Q1_0
      case GgmlType.Q2_0.code    => GgmlType.Q2_0
      case GgmlType.F8_E4M3.code => GgmlType.F8_E4M3
      case GgmlType.COUNT.code   => GgmlType.COUNT
    ,
    _.code
  )

  final case class ContextParams(
      n_ctx: CInt, // text context, 0 = from model
      n_batch: CInt, // logical maximum batch size that can be submitted to llama_decode
      n_ubatch: CInt, // physical maximum batch size
      n_seq_max: CInt, // max number of sequences (i.e. distinct states for recurrent models)
      n_rs_seq: CInt, // number of recurrent-state snapshots per seq for rollback (0 = no rollback) [EXPERIMENTAL]
      n_outputs_max: CInt, // max outputs in a ubatch (0 = n_batch)
      n_outputs_max_per_seq: CInt, // max outputs in a ubatch (0 = n_batch)
      n_threads: CInt, // number of threads to use for generation
      n_threads_batch: CInt, // number of threads to use for batch processing

      ctx_type: ContextType, // set the context type (e.g. MTP)
      rope_scaling_type: RopeScalingType, // RoPE scaling type, from `enum llama_rope_scaling_type`
      pooling_type: PoolingType, // whether to pool (sum) embedding results by sequence id
      attention_type: AttentionType, // attention type to use for embeddings
      flash_attention_type: FlashAttentionType, // when to enable Flash Attention

      rope_freq_base: CFloat, // RoPE base frequency, 0 = from model
      rope_freq_scale: CFloat, // RoPE frequency scaling factor, 0 = from model
      yarn_ext_factor: CFloat, // YaRN extrapolation mix factor, negative = from model
      yarn_attn_factor: CFloat, // YaRN magnitude scaling factor
      yarn_beta_fast: CFloat, // YaRN low correction dim
      yarn_beta_slow: CFloat, // YaRN high correction dim
      yarn_orig_ctx: CInt, // YaRN original context size

      // Callbacks are not supported yet
      cb_eval: Ptr[Any],
      cb_eval_user_data: Ptr[Any],

      // data type for KV cache [EXPERIMENTAL]
      type_k: GgmlType,
      type_v: GgmlType,
      type_act: GgmlType, // data type for activations: GGML_TYPE_F32, or GGML_TYPE_BF16 where the model and the devices support it (else F32) [EXPERIMENTAL]

      moe_cache_size: SizeT, // device cache in bytes for the experts kept in host memory, split among the devices like the layers, 0 = disabled [EXPERIMENTAL]
      moe_cache_cpu_share: CFloat, // share of the MoE cache misses computed on the CPU instead of uploaded, 0 = all uploaded [EXPERIMENTAL]
      moe_cache_host_size: SizeT, // host RAM tier in bytes between the device cache and the model files, 0 = disabled [EXPERIMENTAL]

      // directory for a file that holds the K/V of the sparse attention layers, mapped to host memory, nullptr = off
      // Linux and macOS only [EXPERIMENTAL]
      kv_offload_dir: Ptr[CChar],

      // Callbacks are not supported yet
      abort_callback: Ptr[Any],
      abort_callback_data: Ptr[Any],

      // Booleans
      embeddings: CBool, // if true, extract embeddings (together with logits)
      offload_kqv: CBool, // offload the KQV ops (including the KV cache) to GPU
      no_perf: CBool, // measure performance timings
      op_offload: CBool, // offload host tensor operations to device
      // use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
      // NOTE: setting to false when n_seq_max > 1 can cause bad performance in some cases
      //       ref: https://github.com/ggml-org/llama.cpp/pull/13845#issuecomment-2924800573
      swa_full: CBool,
      // use a unified buffer across the input sequences when computing the attention
      // try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix
      // ref: https://github.com/ggml-org/llama.cpp/pull/14363
      kv_unified: CBool,

      // [EXPERIMENTAL]
      // backend sampler chain configuration (make sure the caller keeps the sampler chains alive)
      // note: the samplers must be sampler chains (i.e. use llama_sampler_chain_init)
      samplers: Ptr[SamplerSeqConfig],
      n_samplers: SizeT,

      // a source/target/parent context
      // can be utilized in various ways, for example by sharing results or llama_memory between 2 contexts
      ctx_other: Ctx
  ) derives Struct

  final case class ModelTensorOverride(pattern: Ptr[CChar], `type`: GgmlType)
      derives Struct

  final case class ModelImatrixData(
      name: Ptr[CChar],
      data: Ptr[CFloat],
      size: SizeT
  ) derives Struct

  final case class ModelProbeData(
      name: Ptr[CChar],
      `type`: GgmlType,
      dkl: CDouble
  ) derives Struct

  final case class ModelQuantizeParams(
      nthread: CInt, // number of threads to use for quantizing, if <=0 will use std::thread::hardware_concurrency()
      ftype: Ftype, // quantize to this llama_ftype
      output_tensor_type: GgmlType, // output tensor type
      token_embedding_type: GgmlType, // token embeddings tensor type
      allow_requantize: CBool, // allow quantizing non-f32/f16 tensors
      quantize_output_tensor: CBool, // quantize output.weight
      only_copy: CBool, // only copy tensors - ftype, allow_requantize and quantize_output_tensor are ignored
      pure: CBool, // quantize all tensors to the default type
      keep_split: CBool, // quantize to the same number of shards
      dry_run: CBool, // calculate and show the final quantization size without performing quantization
      imatrix: Ptr[ModelImatrixData], // pointer to importance matrix data
      kv_overrides: Ptr[ModelKvOverride], // pointer to kv overrides
      tt_overrides: Ptr[ModelTensorOverride], // pointer to tensor overrides
      prune_layers: Ptr[CInt], // pointer to layer indices to prune
      max_buf_size: SizeT, // max bytes of tensor rows kept in memory at once, 0 = default (8 GiB)
      activations: Ptr[ModelImatrixData], // pointer to activations data
      statistics: Ptr[ModelImatrixData], // pointer to statistics data
      stats_schema: Ptr[Ptr[CChar]], // pointer to statistics schema names
      target_bpw: CFloat, // target bits per weight (bpw)
      target_size: CInt, // target file size in bytes
      state_file: Ptr[CChar], // pointer to bpw state file
      target_exclude: Ptr[GgmlType], // pointer to excluded GGML_TYPEs
      abort_callback: Ptr[Any], // callback to abort quantization,
      abort_callback_data: Ptr[Any], // pointer to user data for abort_callback
      dkl_probes: Ptr[ModelProbeData] // pointer to delta-KL
  ) derives Struct

  enum NumaStrategy:
    case DISABLED, DISTRIBUTE, ISOLATE, NUMACTL, MIRROR, COUNT

  given Transform[NumaStrategy, CInt](NumaStrategy.fromOrdinal, _.ordinal)

  final case class LogitBias(token: Token, bias: CFloat) derives Struct

  final case class SamplerChainParams(no_perf: CBool) derives Struct

  final case class ChatMessage(role: Ptr[CChar], content: Ptr[CChar])
      derives Struct

  enum FitStatus:
    case SUCCESS, FAILURE, ERROR

  final case class Embd(data: Ptr[CFloat], n_rows: SizeT, n_embd: SizeT)
      derives Struct

trait Llama derives FSet:
  import Llama.*

  def llama_version(): Ptr[CChar]

  def llama_load_mode_name(load_mode: LoadMode): Ptr[CChar]
  def llama_load_mode_from_str(str: Ptr[CChar]): LoadMode

  def llama_model_default_params(): ModelParams
  def llama_context_default_params(): ContextParams
  def llama_sampler_chain_default_params(): SamplerChainParams
  def llama_model_quantize_default_params(): ModelQuantizeParams

  // Initialize the llama + ggml backend
  // If numa is true, use NUMA optimizations
  // Call once at the start of the program
  def llama_backend_init(): Unit

  // Call once at the end of the program - currently only used for MPI
  def llama_backend_free(): Unit

  def llama_numa_init(strategy: NumaStrategy): Unit

  // Load the model from a file
  // If the file is split into multiple parts, the file name must follow this pattern: <name>-%05d-of-%05d.gguf
  // If the split file name does not follow this pattern, use llama_model_load_from_splits
  def llama_model_load_from_file(
      path_model: Ptr[CChar],
      params: ModelParams
  ): Model

  // Load the model from multiple splits (support custom naming scheme)
  // The paths must be in the correct order
  def llama_model_load_from_splits(
      paths: Ptr[Ptr[CChar]],
      n_paths: SizeT,
      params: ModelParams
  ): Model

  def llama_model_save_to_file(model: Model, path_model: Ptr[CChar]): Unit

  def llama_model_free(model: Model): Unit

  def llama_init_from_model(model: Model, params: ContextParams): Ctx

  // Frees all allocated memory
  def llama_free(ctx: Ctx): Unit

  def llama_time_us(): CInt

  def llama_max_devices(): SizeT
  def llama_max_parallel_sequences(): SizeT
  def llama_max_tensor_buft_overrides(): SizeT

  def llama_supports_mmap(): CBool
  def llama_supports_mlock(): CBool
  def llama_supports_gpu_offload(): CBool
  def llama_supports_rpc(): CBool

  def llama_n_ctx(ctx: Ctx): CInt
  def llama_n_ctx_seq(ctx: Ctx): CInt
  def llama_n_batch(ctx: Ctx): CInt
  def llama_n_ubatch(ctx: Ctx): CInt
  def llama_n_seq_max(ctx: Ctx): CInt
  def llama_n_rs_seq(ctx: Ctx): CInt

  def llama_get_model(ctx: Ctx): Model
  def llama_get_memory(ctx: Ctx): Memory
  def llama_pooling_type(ctx: Ctx): PoolingType

  def llama_model_get_vocab(model: Model): Vocab
  def llama_model_rope_type(model: Model): RopeType

  def llama_model_n_ctx_train(model: Model): CInt
  def llama_model_n_embd(model: Model): CInt
  def llama_model_n_embd_inp(model: Model): CInt
  def llama_model_n_embd_out(model: Model): CInt
  def llama_model_n_embd_nextn(model: Model): CInt
  def llama_model_n_layer(model: Model): CInt
  def llama_model_n_layer_nextn(model: Model): CInt
  def llama_model_n_layer_swa(model: Model): CInt
  def llama_model_n_head(model: Model): CInt
  def llama_model_n_head_kv(model: Model): CInt
  def llama_model_n_swa(model: Model): CInt

  // Get the model's RoPE frequency scaling factor
  def llama_model_rope_freq_scale_train(model: Model): CFloat

  // Returns the number of classifier outputs (only valid for classifier models)
  // Undefined behavior for non-classifier models
  def llama_model_n_cls_out(model: Model): CInt

  // Returns label of classifier output by index (<n_cls_out). Returns nullptr if no label provided
  def llama_model_cls_label(model: Model, i: CInt): Ptr[CChar]

  def llama_vocab_type(vocab: Vocab): VocabType

  def llama_vocab_n_tokens(vocab: Vocab): CInt

  // Get metadata value as a string by key name
  def llama_model_meta_val_str(
      model: Model,
      key: Ptr[CChar],
      buf: Ptr[CChar],
      buf_size: SizeT
  ): CInt

  // Get the number of metadata key/value pairs
  def llama_model_meta_count(model: Model): CInt

  // Get sampling metadata key name. Returns nullptr if the key is invalid
  def llama_model_meta_key_str(key: ModelMetaKey): Ptr[CChar]

  // Get metadata key name by index
  def llama_model_meta_key_by_index(
      model: Model,
      i: CInt,
      buf: Ptr[CChar],
      buf_size: SizeT
  ): CInt

  // Get metadata value as a string by index
  def llama_model_meta_val_str_by_index(
      model: Model,
      i: CInt,
      buf: Ptr[CChar],
      buf_size: SizeT
  ): CInt

  // Get the number of elements, or -1 if there is no such array
  def llama_model_meta_arr_n(model: Model, key: Ptr[CChar]): CInt

  // Get element i, owned by the model; nullptr if not found
  def llama_model_meta_arr_str(
      model: Model,
      key: Ptr[CChar],
      i: CInt
  ): Ptr[CChar]

  // Get a string describing the model type
  def llama_model_desc(model: Model, buf: Ptr[CChar], buf_size: SizeT): CInt

  // Get the model file type (quantization), e.g. LLAMA_FTYPE_MOSTLY_Q8_0
  def llama_model_ftype(model: Model): Ftype

  // Returns the total size of all the tensors in the model in bytes
  def llama_model_size(model: Model): CInt

  // Get the default chat template. Returns nullptr if not available
  // If name is NULL, returns the default chat template
  def llama_model_chat_template(model: Model, name: Ptr[CChar]): Ptr[CChar]

  // Returns the total number of parameters in the model
  def llama_model_n_params(model: Model): CInt

  // Returns true if the model contains an encoder that requires llama_encode() call
  def llama_model_has_encoder(model: Model): CBool

  // Returns true if the model contains a decoder that requires llama_decode() call
  def llama_model_has_decoder(model: Model): CBool

  // For encoder-decoder models, this function returns id of the token that must be provided
  // to the decoder to start generating output sequence. For other models, it returns -1.
  def llama_model_decoder_start_token(model: Model): Token

  // Returns true if the model is recurrent (like Mamba, RWKV, etc.)
  def llama_model_is_recurrent(model: Model): CBool

  // Returns true if the model is hybrid (like Jamba, Granite, etc.)
  def llama_model_is_hybrid(model: Model): CBool

  // Returns true if the model is diffusion-based (like LLaDA, Dream, etc.)
  def llama_model_is_diffusion(model: Model): CBool

  // Returns 0 on success
  def llama_model_quantize(
      fname_inp: Ptr[CChar],
      fname_out: Ptr[CChar],
      params: Ptr[ModelQuantizeParams]
  ): CInt

  //
  // NextX / speculative draft model queries
  //

  def llama_model_dflash_variant(modle: Model): DflashVariant

  // DFlash2 selector: number of candidate tokens the draft keeps per block position from its logits
  // (the packed lattice also holds the top_k x top_k pairwise transition scores); 0 if the model has no selector head
  def llama_model_dflash_selector_top_k(model: Model): CInt

  // returns pointer to the target-model layer indices
  def llama_model_target_layer_ids(model: Model): CInt

  // returns the number of extracted layers from target model
  def llama_model_target_layer_ids_n(model: Model): CInt

  //
  // Adapters
  //

  // Load a LoRA adapter from file
  // The adapter is valid as long as the associated model is not freed
  // All adapters must be loaded before context creation
  def llama_adapter_lora_init(model: Model, path_lora: Ptr[CChar]): LoraAdapter

  // Get metadata value as a string by key name
  def llama_adapter_meta_val_str(
      adapter: LoraAdapter,
      key: Ptr[CChar],
      buf: Ptr[CChar],
      buf_size: SizeT
  ): CInt

  // Get the number of metadata key/value pairs
  def llama_adapter_meta_count(adapter: LoraAdapter): CInt

  // Get metadata key name by index
  def llama_adapter_meta_key_by_index(
      adapter: LoraAdapter,
      i: CInt,
      buf: Ptr[CChar],
      buf_size: SizeT
  ): CInt

  // Get metadata value as a string by index
  def llama_adapter_meta_val_str_by_index(
      adapter: LoraAdapter,
      i: CInt,
      buf: Ptr[CChar],
      buf_size: SizeT
  ): CInt

  // Manually free a LoRA adapter
  // NOTE: loaded adapters that are not manually freed will be freed when the associated model is deleted
  def llama_adapter_lora_free(adapter: LoraAdapter): Unit

  // Get the invocation tokens if the current lora is an alora
  def llama_adapter_get_alora_n_invocation_tokens(adapter: LoraAdapter): CInt
  def llama_adapter_get_alora_invocation_tokens(
      adapter: LoraAdapter
  ): Ptr[Token]

  // Set LoRa adapters on the context. Will only modify if the adapters currently in context are different.
  def llama_set_adapters_lora(
      ctx: Ctx,
      adapters: Ptr[LoraAdapter],
      n_adapters: SizeT,
      scales: Ptr[CFloat]
  ): CInt

  // Apply a loaded control vector to a llama_context, or if data is NULL, clear
  // the currently loaded vector.
  // n_embd should be the size of a single layer's control, and data should point
  // to an n_embd x n_layers buffer starting from layer 1.
  // il_start and il_end are the layer range the vector should apply to (both inclusive)
  // See llama_control_vector_load in common to load a control vector.
  def llama_set_adapter_cvec(
      ctx: Ctx,
      data: Ptr[Float],
      len: SizeT,
      n_embd: CInt,
      il_start: CInt,
      il_end: CInt
  ): CInt

  //
  // Memory
  //

  // Clear the memory contents
  // If data == true, the data buffers will also be cleared together with the metadata
  def llama_memory_clear(mem: Memory, data: CBool): Unit

  // Removes all tokens that belong to the specified sequence and have positions in [p0, p1)
  // Returns false if a partial sequence cannot be removed. Removing a whole sequence never fails
  // seq_id < 0 : match any sequence
  // p0 < 0     : [0,  p1]
  // p1 < 0     : [p0, inf)
  def llama_memory_seq_rm(mem: Memory, seq_id: SeqId, p0: Pos, p1: Pos): CBool

  // Copy all tokens that belong to the specified sequence to another sequence
  // p0 < 0 : [0,  p1]
  // p1 < 0 : [p0, inf)
  def llama_memory_seq_cp(
      mem: Memory,
      seq_id_src: SeqId,
      seq_id_dst: SeqId,
      p0: Pos,
      p1: Pos
  ): Unit

  // Removes all tokens that do not belong to the specified sequence
  def llama_memory_seq_keep(mem: Memory, seq_id: SeqId): Unit

  // Adds relative position "delta" to all tokens that belong to the specified sequence and have positions in [p0, p1)
  // p0 < 0 : [0,  p1]
  // p1 < 0 : [p0, inf)
  def llama_memory_seq_add(
      mem: Memory,
      seq_id: SeqId,
      p0: Pos,
      p1: Pos,
      delta: Pos
  ): Unit

  // Integer division of the positions by factor of `d > 1`
  // p0 < 0 : [0,  p1]
  // p1 < 0 : [p0, inf)
  def llama_memory_seq_div(
      mem: Memory,
      seq_id: SeqId,
      p0: Pos,
      p1: Pos,
      d: CInt
  ): Unit

  // Returns the smallest position present in the memory for the specified sequence
  // This is typically non-zero only for SWA caches
  // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
  // Return -1 if the sequence is empty
  def llama_memory_seq_pos_min(mem: Memory, seq_id: SeqId): Pos

  // Returns the largest position present in the memory for the specified sequence
  // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
  // Return -1 if the sequence is empty
  def llama_memory_seq_pos_max(mem: Memory, seq_id: SeqId): Pos

  // Check if the memory supports shifting
  def llama_memory_can_shift(mem: Memory): CBool

  //
  // Decoding
  //

  // Return batch for single sequence of tokens
  // The sequence ID will be fixed to 0
  // The position of the tokens will be tracked automatically by llama_decode
  //
  // NOTE: this is a helper function to facilitate transition to the new batch API - avoid using it
  def llama_batch_get_one(tokens: Ptr[Token], n_tokens: CInt): Batch

  // Allocates a batch of tokens on the heap that can hold a maximum of n_tokens
  // Each token can be assigned up to n_seq_max sequence ids
  // The batch has to be freed with llama_batch_free()
  // If embd != 0, llama_batch.embd will be allocated with size of n_tokens * embd * sizeof(float)
  // Otherwise, llama_batch.token will be allocated to store n_tokens llama_token
  // The rest of the llama_batch members are allocated with size n_tokens
  // All members are left uninitialized
  def llama_batch_init(n_tokens: CInt, embd: CInt, n_seq_max: CInt): Batch

  // Frees a batch of tokens allocated with llama_batch_init()
  def llama_batch_free(batch: Batch): Unit

  // Process a batch of tokens.
  // In contrast to llama_decode() - this call does not use KV cache.
  // For encode-decoder contexts, processes the batch using the encoder.
  // Can store the encoder output internally for later use by the decoder's cross-attention layers.
  //   0 - success
  // < 0 - error. the memory state is restored to the state before this call
  def llama_encode(ctx: Ctx, batch: Batch): CInt

  // Process a batch of tokens.
  // Requires the context to have a memory.
  // For encode-decoder contexts, processes the batch using the decoder.
  // Positive return values does not mean a fatal error, but rather a warning.
  // Upon fatal-error or abort, the ubatches that managed to be been processed will remain in the memory state of the context
  //   To handle this correctly, query the memory state using llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
  // Upon other return values, the memory state is restored to the state before this call
  //    0 - success
  //    1 - could not find a KV slot for the batch (try reducing the size of the batch or increase the context)
  //    2 - aborted     (processed ubatches will remain in the context's memory)
  //   -1 - invalid input batch
  // < -1 - fatal error (processed ubatches will remain in the context's memory)
  def llama_decode(ctx: Ctx, batch: Batch): CInt

  def llama_batch_ext_init(ctx: Ctx): BatchExt
  def llama_batch_ext_free(batch: BatchExt): Unit
  def llama_batch_ext_clear(batch: BatchExt): Unit

  // Add an input token to the batch, with default values:
  //     id = LLAMA_TOKEN_NULL
  //     embd = nullptr
  //     pos = not set, the caller must set it with llama_batch_ext_set_pos()
  // Returns the batch index (>= 0)
  // On error:
  //     -1: batch is full
  //     -2: token is invalid (id == LLAMA_TOKEN_NULL or invalid embd)
  //     -3: invalid sequence id
  def llama_batch_ext_add(batch: BatchExt, seq_id: SeqId): CInt

  // Add an input token to the batch, with a specified token ID or token embedding
  def llama_batch_ext_add_token(batch: BatchExt, seq_id: SeqId, id: Token): CInt
  def llama_batch_ext_add_embd(batch: BatchExt, seq_id: SeqId, embd: Embd): CInt

  // Add the token at index idx in the batch to another sequence id. The position will stays the same.
  // Note: this should be called before other _set() functions
  def llama_batch_ext_add_seq(batch: BatchExt, idx: CInt, seq_id: SeqId): CBool

  // Set the token embedding for the token at index idx in the batch
  // use it after llama_batch_ext_add_token() to have an entry with both a token id and an embedding
  def llama_batch_ext_set_embd_token(
      batch: BatchExt,
      idx: CInt,
      embd: Embd
  ): CBool

  // Set the "state" embedding for the token at index idx in the batch
  // "state" here means extra hidden state carried over from a previous stage, e.g.:
  //   - MTP: state from N layers of the target model
  //   - Qwen3 VL (deepstack): state from N layers of the vision encoder
  //   - LiliCorr: context embeddings for the transformers
  // Returns false if the context does not take a state embedding (MTP and LiliCorr contexts do)
  def llama_batch_ext_set_embd_state(
      batch: BatchExt,
      idx: CInt,
      embd: Embd
  ): CBool

  // Add an entry whose embedding is row `row` of the layer input device buffer of ctx_other.
  // All entries of the batch must be of this kind. Positions are set with llama_batch_ext_set_pos(), n_pos_per_embd of them.
  // Returns the batch index (>= 0), or the llama_batch_ext_add() error codes.
  def llama_batch_ext_add_embd_row(
      batch: BatchExt,
      seq_id: SeqId,
      row: CInt
  ): CBool

  // The state of entry idx is row `row` of the h_nextn device buffer of the context set with llama_set_ctx_state_src().
  // All entries of a batch have a state row, or none.
  def llama_batch_ext_set_embd_state_row(
      batch: BatchExt,
      idx: CInt,
      row: CInt
  ): CBool

  // Set if output embeddings should be available for the token at index idx in the batch
  // Note: for now, this is equivalent to setting the output logits
  def llama_batch_ext_set_output_embd(
      batch: BatchExt,
      idx: CInt,
      value: CBool
  ): CBool

  // Set output logits for the token at index idx in the batch
  // Note: for now, this is equivalent to setting the output embd
  def llama_batch_ext_set_output_logits(
      batch: BatchExt,
      idx: CInt,
      value: CBool
  ): CBool

  // Set custom position for the token at index idx in the batch
  // For M-RoPE models:
  //     - Embedding tokens must have n_pos_per_embd positions per token, in order [t, y, x, z]; t is also the KV cache position
  //     - Text token only requires one single position per token
  def llama_batch_ext_set_pos(batch: BatchExt, idx: CInt, pos: Ptr[Pos]): CBool

  // Return values are the same as llama_decode()
  def llama_process(ctx: Ctx, `type`: ProcessType, batch: BatchExt): CInt

  // Set the number of threads used for decoding
  // n_threads is the number of threads used for generation (single token)
  // n_threads_batch is the number of threads used for prompt and batch processing (multiple tokens)
  def llama_set_n_threads(
      ctx: Ctx,
      n_threads: CInt,
      n_threads_batch: CInt
  ): Unit

  // Get the number of threads used for generation of a single token.
  def llama_n_threads(ctx: Ctx): CInt

  // Get the number of threads used for prompt and batch processing (multiple token).
  def llama_n_threads_batch(ctx: Ctx): CInt

  // Set whether the context outputs embeddings or not
  def llama_set_embeddings(ctx: Ctx, embeddings: CBool): Unit

  // Set whether to use causal attention or not
  // If set to true, the model will only attend to the past tokens
  def llama_set_causal_attn(ctx: Ctx, causal_attn: CBool): Unit

  // Returns whether the context is currently using causal attention
  def llama_get_causal_attn(ctx: Ctx): CBool

  // Set abort callback
  def llama_set_abort_callback(
      ctx: Ctx,
      abort_callback: Ptr[Any],
      abort_callback_data: Ptr[Any]
  ): Unit

  // Wait until all computations are finished
  // This is automatically done when using one of the functions below to obtain the computation results
  // and is not necessary to call it explicitly in most cases
  def llama_synchronize(ctx: Ctx): Unit

  // Token logits obtained from the last call to llama_decode()
  // The logits for which llama_batch.logits[i] != 0 are stored contiguously
  // in the order they have appeared in the batch.
  // Rows: number of tokens for which llama_batch.logits[i] != 0
  // Cols: n_vocab
  def llama_get_logits(ctx: Ctx): Ptr[Float]

  // Logits for the ith token. For positive indices, Equivalent to:
  // llama_get_logits(ctx) + ctx->output_ids[i]*n_vocab
  // Negative indicies can be used to access logits in reverse order, -1 is the last logit.
  // returns NULL for invalid ids.
  def llama_get_logits_ith(ctx: Ctx, i: CInt): Ptr[Float]

  // Get all output token embeddings.
  // when pooling_type == LLAMA_POOLING_TYPE_NONE or when using a generative model,
  // the embeddings for which llama_batch.logits[i] != 0 are stored contiguously
  // in the order they have appeared in the batch.
  // shape: [n_outputs*n_embd]
  // Otherwise, returns NULL.
  def llama_get_embeddings(ctx: Ctx): Ptr[Float]

  // Get the embeddings for the ith token. For positive indices, Equivalent to:
  // llama_get_embeddings(ctx) + ctx->output_ids[i]*n_embd
  // Negative indicies can be used to access embeddings in reverse order, -1 is the last embedding.
  // shape: [n_embd] (1-dimensional)
  // returns NULL for invalid ids.
  def llama_get_embeddings_ith(ctx: Ctx, i: CInt): Ptr[Float]

  // Get the embeddings for a sequence id
  // Returns NULL if pooling_type is LLAMA_POOLING_TYPE_NONE
  // when pooling_type == LLAMA_POOLING_TYPE_RANK, returns float[n_cls_out] with the rank(s) of the sequence
  // otherwise: float[n_embd] (1-dimensional)
  def llama_get_embeddings_seq(ctx: Ctx, seq_id: SeqId): Ptr[Float]

  //
  // NextN / speculative decoding API
  //

  // Set whether the context outputs nextn embeddings or not
  // If masked == true,  output the embeddings only for the tokens with batch.logits != 0
  // If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
  def llama_set_embeddings_nextn(ctx: Ctx, value: CBool, masked: CBool): Unit

  // Select which appended NextN block the DECODER_MTP graph runs (offset past
  // the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
  // chain multiple trained NextN heads. Default 0 (first head).
  def llama_set_nextn_layer_offset(ctx: Ctx, offset: CInt): Unit

  // Get all nextn embeddings, mirroring llama_get_embeddings()
  def llama_get_embeddings_nextn(ctx: Ctx): Ptr[CFloat]

  // Get the nextn embeddings for the ith token, mirroring llama_get_embeddings_ith()
  def llama_get_embeddings_nextn_ith(ctx: Ctx, i: CInt): Ptr[CFloat]

  // Set whether the context outputs the input embeddings of a specific layer
  def llama_set_embeddings_layer_inp(ctx: Ctx, lid: CInt, value: CBool): Unit

  // Get the input embeddings of a specific layer, mirroring llama_get_embeddings()
  def llama_get_embeddings_layer_inp(ctx: Ctx, lid: CInt): Ptr[CFloat]

  // Write the enabled layer inputs to a device buffer [n_layer_inp*n_embd, n_batch] instead of host memory.
  // Row r holds the token at batch index r, layers in ascending layer id order.
  def llama_set_embeddings_layer_inp_dev(ctx: Ctx, value: CBool): Unit

  // Whether decode accepts entries added with llama_batch_ext_add_embd_row()
  // (needs a DFlash/DSpark decoder context whose ctx_other has a layer input device buffer).
  def llama_supports_embd_row(ctx: Ctx): CBool

  // Write the unmasked h_nextn rows (see llama_set_embeddings_nextn) of each decode to a device buffer
  // [n_embd_nextn, n_batch + n_seq_max] instead of host memory: row r < n_batch is the token at batch index r of the last decode,
  // row n_batch + s is free for the caller, e.g. for seq s (see llama_set_embeddings_nextn_rows()).
  // Returns false if the buffer cannot be used, the rows are then extracted to host memory.
  def llama_set_embeddings_nextn_dev(ctx: Ctx, value: CBool): CBool

  // Copy rows of the h_nextn device buffer to or from host memory, ordered after the last decode and its readers
  def llama_get_embeddings_nextn_rows(
      ctx: Ctx,
      row0: CInt,
      n_rows: CInt,
      out: Ptr[CFloat]
  ): CBool
  def llama_set_embeddings_nextn_rows(
      ctx: Ctx,
      row0: CInt,
      n_rows: CInt,
      data: Ptr[CFloat]
  ): CBool

  // Read the state rows of batches (see llama_batch_ext_set_embd_state_row()) from the h_nextn device buffer of ctx_src.
  // Returns whether decode accepts batches with state rows.
  def llama_set_ctx_state_src(ctx: Ctx, ctx_src: Ctx): CBool

  // The paired context (llama_context_params::ctx_other), e.g. the target context of a draft context; may be nullptr
  def llama_get_ctx_other(ctx: Ctx): Ctx

  //
  // backend sampling API [EXPERIMENTAL]
  // note: use only if the llama_context was created with at least one llama_sampler_seq_config
  //

  // Get the backend sampled token for the ith token.
  // With multiple outputs, sampler state advances when the token is accepted,
  // not when it is read through this function.
  // When accepting multiple outputs, accept a contiguous prefix in output order.
  // Returns LLAMA_TOKEN_NULL if no token was sampled.
  def llama_get_sampled_token_ith(ctx: Ctx, i: CInt): Token

  // Get the backend sampled probabilities for the ith token
  // The index matches llama_get_sampled_token_ith().
  // Returns NULL if no probabilities were generated.
  def llama_get_sampled_probs_ith(ctx: Ctx, i: CInt): Ptr[CFloat]
  def llama_get_sampled_probs_count_ith(ctx: Ctx, i: CInt): CInt

  // Get the backend sampled logits for the ith token
  // Returns NULL if no logits were sampled.
  def llama_get_sampled_logits_ith(ctx: Ctx, i: CInt): Ptr[CFloat]
  def llama_get_sampled_logits_count_ith(ctx: Ctx, i: CInt): CInt

  // Get the backend sampled candidates (token ids) for the ith token
  // These are needed to map probability/logit indices to vocab token ids.
  // Returns NULL if no candidates were sampled.
  def llama_get_sampled_candidates_ith(ctx: Ctx, i: CInt): Ptr[Token]
  def llama_get_sampled_candidates_count_ith(ctx: Ctx, i: CInt): CInt

  //
  // Vocab
  //

  def llama_vocab_get_text(vocab: Vocab, token: Token): Ptr[CChar]

  def llama_vocab_get_score(vocab: Vocab, token: Token): CFloat

  def llama_vocab_get_attr(vocab: Vocab, token: Token): TokenAttr

  // Check if the token is supposed to end generation (end-of-generation, eg. EOS, EOT, etc.)
  def llama_vocab_is_eog(vocab: Vocab, token: Token): CBool

  // Identify if Token Id is a control token or a render-able token
  def llama_vocab_is_control(vocab: Vocab, token: Token): CBool

  // Special tokens
  def llama_vocab_bos(vocab: Vocab): Token
  def llama_vocab_eos(vocab: Vocab): Token
  def llama_vocab_eot(vocab: Vocab): Token
  def llama_vocab_sep(vocab: Vocab): Token
  def llama_vocab_nl(vocab: Vocab): Token
  def llama_vocab_pad(vocab: Vocab): Token
  def llama_vocab_mask(vocab: Vocab): Token

  def llama_vocab_get_add_bos(vocab: Vocab): CBool
  def llama_vocab_get_add_eos(vocab: Vocab): CBool
  def llama_vocab_get_add_sep(vocab: Vocab): CBool

  def llama_vocab_get_suppress_tokens(
      vocab: Vocab,
      n_suppress_tokens: Ptr[CInt]
  ): Ptr[Token]

  def llama_vocab_fim_pre(vocab: Vocab): Token
  def llama_vocab_fim_suf(vocab: Vocab): Token
  def llama_vocab_fim_mid(vocab: Vocab): Token
  def llama_vocab_fim_pad(vocab: Vocab): Token
  def llama_vocab_fim_rep(vocab: Vocab): Token
  def llama_vocab_fim_sep(vocab: Vocab): Token

  //
  // Tokenization
  //

  /// @details Convert the provided text into tokens.
  /// @param tokens The tokens pointer must be large enough to hold the resulting tokens.
  /// @return Returns the number of tokens on success, no more than n_tokens_max
  /// @return Returns a negative number on failure - the number of tokens that would have been returned
  /// @return Returns INT32_MIN on overflow (e.g., tokenization result size exceeds int32_t limit)
  /// @param add_special Allow to add BOS and EOS tokens if model is configured to do so.
  /// @param parse_special Allow tokenizing special and/or control tokens which otherwise are not exposed and treated
  ///                      as plaintext. Does not insert a leading space.
  def llama_tokenize(
      vocab: Vocab,
      text: Ptr[CChar],
      text_len: CInt,
      tokens: Ptr[Token],
      n_tokens_max: CInt,
      add_special: CBool,
      parse_special: CBool
  ): CInt

  // Token Id -> Piece.
  // Uses the vocabulary in the provided context.
  // Does not write null terminator to the buffer.
  // User can skip up to 'lstrip' leading spaces before copying (useful when encoding/decoding multiple tokens with 'add_space_prefix')
  // @param special If true, special tokens are rendered in the output.
  def llama_token_to_piece(
      vocab: Vocab,
      token: Token,
      buf: Ptr[CChar],
      length: CInt,
      lstrip: CInt,
      special: CBool
  ): CInt

  /// @details Convert the provided tokens into text (inverse of llama_tokenize()).
  /// @param text The char pointer must be large enough to hold the resulting text.
  /// @return Returns the number of chars/bytes on success, no more than text_len_max.
  /// @return Returns a negative number on failure - the number of chars/bytes that would have been returned.
  /// @param remove_special Allow to remove BOS and EOS tokens if model is configured to do so.
  /// @param unparse_special If true, special tokens are rendered in the output.
  def llama_detokenize(
      vocab: Vocab,
      tokens: Ptr[Token],
      n_tokens: CInt,
      text: Ptr[CChar],
      text_len_max: CInt,
      remove_special: CBool,
      unparse_special: CBool
  ): CInt

  //
  // Chat templates
  //

  /// Apply chat template. Inspired by hf apply_chat_template() on python.
  /// NOTE: This function does not use a jinja parser. It only support a pre-defined list of template. See more: https://github.com/ggml-org/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template
  /// @param tmpl A Jinja template to use for this chat.
  /// @param chat Pointer to a list of multiple llama_chat_message
  /// @param n_msg Number of llama_chat_message in this chat
  /// @param add_ass Whether to end the prompt with the token(s) that indicate the start of an assistant message.
  /// @param buf A buffer to hold the output formatted prompt. The recommended alloc size is 2 * (total number of characters of all messages)
  /// @param length The size of the allocated buffer
  /// @return The total number of bytes of the formatted prompt. If is it larger than the size of buffer, you may need to re-alloc it and then re-apply the template.
  def llama_chat_apply_template(
      tmpl: Ptr[CChar],
      chat: Ptr[ChatMessage],
      n_msg: SizeT,
      add_ass: CBool,
      buf: Ptr[CChar],
      length: CInt
  ): CInt

  // Get list of built-in chat templates
  def llama_chat_builtin_templates(output: Ptr[Ptr[CChar]], len: SizeT): CInt

  //
  // Sampling API
  //

  // [EXPERIMENTAL]
  // attach a sampler to the context
  // note: prefer initializing the context with llama_context_params.samplers when possible
  def llama_set_sampler(ctx: Ctx, llama_seq_id: SeqId, smpl: Sampler): CBool

  def llama_sampler_init(iface: Ptr[Any], ctx: Ctx): Sampler
  def llama_sampler_name(sampler: Sampler): Ptr[CChar]
  def llama_sampler_accept(sampler: Sampler, token: Token): Unit
  def llama_sampler_apply(
      sampler: Sampler,
      candidates: Ptr[TokenDataArray]
  ): Unit
  def llama_sampler_reset(sampler: Sampler): Unit
  def llama_sampler_clone(sampler: Sampler): Sampler
  def llama_sampler_copy(src: Sampler, dst: Sampler): Unit
  // important: do not free if the sampler has been added to a llama_sampler_chain (via llama_sampler_chain_add)
  def llama_sampler_free(sampler: Sampler): Unit

  def llama_sampler_chain_init(params: SamplerChainParams): Sampler

  // important: takes ownership of the sampler object and will free it when llama_sampler_free is called
  def llama_sampler_chain_add(chain: Sampler, smpl: Sampler): Unit

  // return NULL if:
  //   - the sampler is NULL
  //   - the sampler is not a llama_sampler_chain
  //   - the index is out of bounds, unless i == -1
  //   - if i == -1, returns the chain itself (can be used to check if the sampler is a chain)
  def llama_sampler_chain_get(chain: Sampler, i: CInt): Sampler

  // the total number of samplers in the chain
  def llama_sampler_chain_n(chain: Sampler): CInt

  // after removing a sampler, the chain will no longer own it, and it will not be freed when the chain is freed
  def llama_sampler_chain_remove(chain: Sampler, i: CInt): Sampler

  // Available samplers:

  def llama_sampler_init_greedy(): Sampler

  // seed == LLAMA_DEFAULT_SEED to use a random seed.
  def llama_sampler_init_dist(seed: CInt): Sampler

  /// @details Top-K sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
  /// Setting k <= 0 makes this a noop
  def llama_sampler_init_top_k(k: CInt): Sampler

  /// @details Nucleus sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
  def llama_sampler_init_top_p(p: CFloat, min_keep: SizeT): Sampler

  /// @details Minimum P sampling as described in https://github.com/ggml-org/llama.cpp/pull/3841
  def llama_sampler_init_min_p(p: CFloat, min_keep: SizeT): Sampler

  /// @details Locally Typical Sampling implementation described in the paper https://arxiv.org/abs/2202.00666.
  def llama_sampler_init_typical(p: CFloat, min_keep: SizeT): Sampler

  /// #details Updates the logits l_i` = l_i/t. When t <= 0.0f, the maximum logit is kept at it's original value, the rest are set to -inf
  def llama_sampler_init_temp(t: CFloat): Sampler

  /// @details Dynamic temperature implementation (a.k.a. entropy) described in the paper https://arxiv.org/abs/2309.02772.
  def llama_sampler_init_temp_ext(
      t: CFloat,
      delta: CFloat,
      exponent: CFloat
  ): Sampler

  /// @details XTC sampler as described in https://github.com/oobabooga/text-generation-webui/pull/6335
  def llama_sampler_init_xtc(
      p: CFloat,
      t: CFloat,
      min_keep: SizeT,
      seed: CInt
  ): Sampler

  /// @details Top n sigma sampling as described in academic paper "Top-nσ: Not All Logits Are You Need" https://arxiv.org/pdf/2411.07641
  def llama_sampler_init_top_n_sigma(n: CFloat): Sampler

  /// @details Mirostat 1.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
  /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
  /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
  /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
  /// @param m The number of tokens considered in the estimation of `s_hat`. This is an arbitrary value that is used to calculate `s_hat`, which in turn helps to calculate the value of `k`. In the paper, they use `m = 100`, but you can experiment with different values to see how it affects the performance of the algorithm.
  /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
  def llama_sampler_init_mirostat(
      n_vocab: CInt,
      seed: CInt,
      tau: CFloat,
      eta: CFloat,
      m: CInt
  ): Sampler

  /// @details Mirostat 2.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
  /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
  /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
  /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
  /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
  def llama_sampler_init_mirostat_v2(
      seed: CInt,
      tau: CFloat,
      eta: CFloat
  ): Sampler

  /// @details Intializes a GBNF grammar, see grammars/README.md for details.
  /// @param vocab The vocabulary that this grammar will be used with.
  /// @param grammar_str The production rules for the grammar, encoded as a string. Returns an empty grammar if empty. Returns NULL if parsing of grammar_str fails.
  /// @param grammar_root The name of the start symbol for the grammar.
  def llama_sampler_init_grammar(
      vocab: Vocab,
      grammar_str: Ptr[CChar],
      grammar_root: Ptr[CChar]
  ): Sampler

  /// @details Lazy grammar sampler, introduced in https://github.com/ggml-org/llama.cpp/pull/9639
  /// @param trigger_patterns A list of patterns that will trigger the grammar sampler. Pattern will be matched from the start of the generation output, and grammar sampler will be fed content starting from its first match group.
  /// @param trigger_tokens A list of tokens that will trigger the grammar sampler. Grammar sampler will be fed content starting from the trigger token included.
  def llama_sampler_init_grammar_lazy_patterns(
      vocab: Vocab,
      grammar_str: Ptr[CChar],
      grammar_root: Ptr[CChar],
      trigger_patterns: Ptr[Ptr[CChar]],
      num_trigger_patterns: SizeT,
      trigger_tokens: Ptr[Token],
      num_trigger_tokens: SizeT
  ): Sampler

  /// NOTE: Avoid using on the full vocabulary as searching for repeated tokens can become slow. For example, apply top-k or top-p sampling first.
  def llama_sampler_init_penalties(
      n_vocab: CInt,
      penalty_last_n: CInt,
      penalty_repeat: CFloat,
      penalty_freq: CFloat,
      penalty_present: CFloat
  ): Sampler

  ///  @details DRY sampler, designed by p-e-w, as described in: https://github.com/oobabooga/text-generation-webui/pull/5677, porting Koboldcpp implementation authored by pi6am: https://github.com/LostRuins/koboldcpp/pull/982
  def llama_sampler_init_dry(
      vocab: Vocab,
      dry_multiplier: CFloat,
      dry_base: CFloat,
      dry_allowed_length: CInt,
      dry_penalty_last_n: CInt,
      seq_breakers: Ptr[Ptr[CChar]],
      num_breakers: SizeT
  ): Sampler

  /// adaptive-p: select tokens near a configurable target probability over time.
  ///
  /// the adaptive-p sampler transforms the token probability distribution to favor tokens
  /// that fall near a user-configurable probability target.
  ///
  /// internally, the sampler maintains an exponential moving average of the *ORIGINAL*
  /// probabilities of selected tokens at each sampling step. it uses this EMA to compute an
  /// adapted target probability at each sampling step, thus maintaining the desired target
  /// probability over time.
  ///
  /// adaptive-p selects a token ID rather than just mutating candidates, so it must be last
  /// in the sampler chain (like mirostat, dist, greedy).
  ///
  /// only mild truncation before this sampler is recommended. we suggest applying min-p
  /// before adaptive-p as the only other active sampler in the chain.
  ///
  /// @param target select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
  /// @param decay  EMA decay for adaptation; history ≈ 1/(1-decay) tokens (valid range 0.0 - 0.99)
  /// @param seed   RNG seed
  ///
  /// ref: https://github.com/ggml-org/llama.cpp/pull/17927
  ///
  def llama_sampler_init_adaptive_p(
      target: CFloat,
      decay: CFloat,
      seed: CInt
  ): Sampler

  def llama_sampler_init_logit_bias(
      n_vocab: CInt,
      n_logit_bias: CInt,
      logit_bias: Ptr[LogitBias]
  ): Sampler

  // this sampler is meant to be used for fill-in-the-middle infilling
  // it's supposed to be used after top_k + top_p sampling
  //
  // 1. if the sum of the EOG probs times the number of candidates is higher than the sum of the other probs -> pick EOG
  // 2. combine probs of tokens that have the same prefix
  //
  // example:
  //
  // - before:
  //   "hel":   0.5
  //   "hell":  0.2
  //   "hello": 0.1
  //   "dummy": 0.1
  //
  // - after:
  //   "hel":   0.8
  //   "dummy": 0.1
  //
  // 3. discard non-EOG tokens with low prob
  // 4. if no tokens are left -> pick EOT
  def llama_sampler_init_infill(vocab: Vocab): Sampler

  // Returns the seed used by the sampler if applicable, LLAMA_DEFAULT_SEED otherwise
  def llama_sampler_get_seed(smpl: Sampler): CInt

  /// @details Sample and accept a token from the idx-th output of the last evaluation
  //
  // Shorthand for:
  //    const auto * logits = llama_get_logits_ith(ctx, idx);
  //    llama_token_data_array cur_p = { ... init from logits ... };
  //    llama_sampler_apply(smpl, &cur_p);
  //    auto token = cur_p.data[cur_p.selected].id;
  //    llama_sampler_accept(smpl, token);
  //    return token;
  // Returns the sampled token
  def llama_sampler_sample(smpl: Sampler, ctx: Ctx, idx: CInt): Token

  //
  // Model split
  //

  /// @details Build a split GGUF final path for this chunk.
  ///          llama_split_path(split_path, sizeof(split_path), "/models/ggml-model-q4_0", 2, 4) => split_path = "/models/ggml-model-q4_0-00002-of-00004.gguf"
  //  Returns the split_path length.
  def llama_split_path(
      split_path: Ptr[CChar],
      maxlen: SizeT,
      path_prefix: Ptr[CChar],
      split_no: CInt,
      split_count: CInt
  ): CInt

  /// @details Extract the path prefix from the split_path if and only if the split_no and split_count match.
  ///          llama_split_prefix(split_prefix, 64, "/models/ggml-model-q4_0-00002-of-00004.gguf", 2, 4) => split_prefix = "/models/ggml-model-q4_0"
  //  Returns the split_prefix length.
  def llama_split_prefix(
      split_prefix: Ptr[CChar],
      maxlen: SizeT,
      split_path: Ptr[CChar],
      split_no: CInt,
      split_count: CInt
  ): CInt

  // Print system information
  def llama_print_system_info(): Ptr[CChar]

  def llama_flash_attn_type_name(
      flash_attn_type: FlashAttentionType
  ): Ptr[CChar]
