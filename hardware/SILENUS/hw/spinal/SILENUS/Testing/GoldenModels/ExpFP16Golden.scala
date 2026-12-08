package SILENUS.Testing.GoldenModels


// Functional model of SILENUS's three-stage Q22 exponential approximation.
// The model maps input bits to result bits; the testbench checks clock timing.
object ExpFP16Golden {
  private val FracWidth = 22
  private val One = BigInt(1) << FracWidth
  private val FracMask = One - 1

  // Unsigned round-to-nearest-even, also allowing exact left shifts.
  private def roundShift(value: BigInt, drop: Int): BigInt = {
    require(value >= 0)
    if (drop <= 0) value << -drop
    else {
      val truncated = value >> drop
      val remainder = value - (truncated << drop)
      val half = BigInt(1) << (drop - 1)
      truncated + (if (remainder > half || (remainder == half && truncated.testBit(0))) 1 else 0)
    }
  }

  // Q30 coefficients from exp_taylor3_estrin_stage1_pipe_param.v, rounded to Q22.
  private val C1 = roundShift(BigInt("2c5c85fe", 16), 30 - FracWidth) & FracMask
  private val C2 = roundShift(BigInt("0f5fdf00", 16), 30 - FracWidth) & FracMask
  private val C3 = roundShift(BigInt("038d611b", 16), 30 - FracWidth) & FracMask

  // Encode fraction * 2^(-FracWidth-n). Software normalization uses the leading
  // bit rather than the range-specific fixed slices in the Verilog encoder.
  private def encodeFP16(fraction: BigInt, n: Int): Int = {
    if (fraction == 0) return 0
    val leading = fraction.bitLength - 1
    val exponent = leading - FracWidth - n

    if (exponent >= -14) {
      var significand = roundShift(fraction, leading - 10)
      var expField = exponent + 15
      if (significand >= 2048) {
        significand >>= 1
        expField += 1
      }
      if (expField >= 31) 0x7c00
      else (expField << 10) | (significand.toInt & 0x03ff)
    } else {
      val subnormal = roundShift(fraction, FracWidth + n - 24)
      if (subnormal >= 1024) 0x0400 else subnormal.toInt
    }
  }

  def evaluate(inputBits: Int): Int = {
    require(inputBits >= 0 && inputBits <= 0xffff, "Input must be a 16-bit FP16 encoding")
    val negative = (inputBits & 0x8000) != 0
    val magnitude = inputBits & 0x7fff
    val exponent = (inputBits >>> 10) & 0x1f
    val mantissa = inputBits & 0x03ff

    if (magnitude == 0) return 0x3c00
    if (exponent == 31) return if (negative && mantissa == 0) 0x0000 else 0x7e00
    if (!negative) return 0x7e00
    if (magnitude >= 0x4c56) return 0x0000

    // -x * log2(e) = n + r. Range reduction first rounds to Q24, then to Q22.
    val absQ24 = if (exponent == 0) BigInt(mantissa)
      else BigInt(1024 + mantissa) << (exponent - 1)
    val reducedQ24 = roundShift(absQ24 * 24204406, 24)
    var n = ((reducedQ24 >> 24) & 63).toInt
    var r = roundShift(reducedQ24 & 0xffffff, 24 - FracWidth)
    if (r == One) {
      r = BigInt(0)
      n = (n + 1) & 63
    }

    // 2^-r ~= (1 - C1*r) + r^2*(C2 - C3*r), with the DUT's intermediate RNE
    // and register widths. The smaller inner register contains FracWidth-2 bits.
    val r2 = roundShift(r * r, FracWidth) & FracMask
    val base = (One - roundShift(C1 * r, FracWidth)) & ((One << 1) - 1)
    val inner = (C2 - (roundShift(C3 * r, FracWidth) & FracMask)) & ((One >> 2) - 1)
    val correction = roundShift(inner * r2, FracWidth)
    val fraction = (base + correction) & ((One << 1) - 1)
    encodeFP16(fraction, n)
  }
}
