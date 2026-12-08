package SILENUS.MSA

import spinal.core._
import spinal.core.sim._
import SILENUS.Config
import scala.language.postfixOps


case class MSA_Row_INT8(
                         BlockCount: Int = 8,
                         PECount   : Int = 16,
                         DataWidth : Int = 8,
                         AccuWidth : Int = 32,
                       ) extends Component {

  val io = new Bundle {
    val K0_In       = in  SInt(DataWidth bits)
    val K1_In       = in  SInt(DataWidth bits)
    val KChain_Out  = out SInt(DataWidth bits)
    val KBypass_Out = out SInt(DataWidth bits)
    val KSelect     = in  Bits(BlockCount bits)

    val QLoad_In    = in  Vec(Vec(SInt(DataWidth bits), PECount), BlockCount)
    val QLoad_Out   = out Vec(Vec(SInt(DataWidth bits), PECount), BlockCount)
    val QBankSel    = in  Bool()
    val QLoadEn     = in  Bool()

    val PSum_In     = in  Vec(Vec(SInt(AccuWidth bits), PECount), BlockCount)
    val PSum_Out    = out Vec(Vec(SInt(AccuWidth bits), PECount), BlockCount)
  }
  noIoPrefix()


  // * QBlock Array
  val QBlocks = Array.fill(BlockCount)(
    MSA_QBlock_INT8(
      PECount = PECount,
      DataWidth = DataWidth,
      AccuWidth = AccuWidth
    )
  )


  // * Per-Block Q, PSum, and Control Connections
  for (block <- 0 until BlockCount) {
    QBlocks(block).io.QLoad_In := io.QLoad_In(block)
    io.QLoad_Out(block) := QBlocks(block).io.QLoad_Out

    QBlocks(block).io.PSum_In := io.PSum_In(block)
    io.PSum_Out(block) := QBlocks(block).io.PSum_Out

    QBlocks(block).io.QBankSel := io.QBankSel
    QBlocks(block).io.QLoadEn := io.QLoadEn
    QBlocks(block).io.KSelect := io.KSelect(block)
  }


  // * K0 Compute Chain
  for (block <- 0 until BlockCount) {
    if (block == 0) {
      QBlocks(block).io.KChain_In := io.K0_In
    } else {
      QBlocks(block).io.KChain_In := QBlocks(block - 1).io.KChain_Out
    }
  }


  // * K1 Block-Bypass Chain
  for (block <- 0 until BlockCount) {
    if (block == 0) {
      QBlocks(block).io.KBypass_In := io.K1_In
    } else {
      QBlocks(block).io.KBypass_In := QBlocks(block - 1).io.KBypass_Out
    }
  }


  // * Outputs
  io.KChain_Out := QBlocks(BlockCount - 1).io.KChain_Out
  io.KBypass_Out := QBlocks(BlockCount - 1).io.KBypass_Out

}


object MSA_Row_INT8_Gen extends App {
  Config.setGenSubDir(s"/MSA/MSA_Row_INT8")
  Config.spinal.generateVerilog(
    MSA_Row_INT8(
      BlockCount = 4,
      PECount = 4
    )
  ).printRtl().mergeRTLSource()
}


// Compatibility entry point; PE, QBlock and Row cases are combined in Testing/.
object MSA_Row_INT8_Sim {
  def main(args: Array[String]): Unit =
    SILENUS.Testing.TestCase.Test_MSA_Row_INT8.main(args)
}
