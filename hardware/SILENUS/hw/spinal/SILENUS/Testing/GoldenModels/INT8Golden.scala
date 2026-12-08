package SILENUS.Testing.GoldenModels


// Pure software arithmetic for signed INT8 inputs and finite-width accumulators.
// BigInt keeps the reference calculation independent of host integer overflow.
object INT8Golden {

  def wrapSigned(value: BigInt, width: Int): BigInt = {
    require(width > 0, "Signed width must be positive")
    val modulus = BigInt(1) << width
    val bits = value & (modulus - 1)
    if (bits.testBit(width - 1)) bits - modulus else bits
  }

  def mac(a: Int, b: Int, psum: BigInt, accuWidth: Int = 32): BigInt =
    wrapSigned(BigInt(a) * BigInt(b) + psum, accuWidth)

  def dot(q: Seq[Int], k: Seq[Int], psum: BigInt = BigInt(0), accuWidth: Int = 32): BigInt = {
    require(q.length == k.length, "Dot-product operands must have the same length")
    val products = q.zip(k).map { case (a, b) => BigInt(a) * BigInt(b) }
    wrapSigned(products.foldLeft(psum)(_ + _), accuWidth)
  }

  // Match the signed arithmetic right shift used by the 16-input mean output.
  // For example, -17 >> 4 is -2, whereas ordinary integer division gives -1.
  def mean16(signedSum: BigInt): BigInt = signedSum >> 4
}
