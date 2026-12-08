package SILENUS.MSA

import spinal.core._
import spinal.core.sim._
import SILENUS.Config
import scala.language.postfixOps


case class MSA_SA_INT8(
                        RowCount  : Int = 128,
                        BlockCount: Int = 8,
                        PECount   : Int = 16,
                        DataWidth : Int = 8,
                        AccuWidth : Int = 32,
                      ) extends Component {

  val io = new Bundle {
    val K0_In      = in Vec(SInt(DataWidth bits), RowCount)
    val K1_In      = in Vec(SInt(DataWidth bits), RowCount)
    val KSelectTop = in Bits(BlockCount bits)

    val QLoad_In   = in Vec(Vec(SInt(DataWidth bits), PECount), BlockCount)
    val QBankSel   = in Bool()
    val QLoadEn    = in Bool()

    val PSum_In    = in  Vec(Vec(SInt(AccuWidth bits), PECount), BlockCount)
    val PSum_Out   = out Vec(Vec(SInt(AccuWidth bits), PECount), BlockCount)
  }
  noIoPrefix()


  // * Row Array
  val Rows = Array.fill(RowCount)(
    MSA_Row_INT8(
      BlockCount = BlockCount,
      PECount = PECount,
      DataWidth = DataWidth,
      AccuWidth = AccuWidth
    )
  )


  // * Per-Row K Inputs, Common Controls, and KSelect Pipeline
  val KSelectRows = Vec(Bits(BlockCount bits), RowCount)

  for (row <- 0 until RowCount) {
    Rows(row).io.K0_In := io.K0_In(row)
    Rows(row).io.K1_In := io.K1_In(row)
    Rows(row).io.QBankSel := io.QBankSel
    Rows(row).io.QLoadEn := io.QLoadEn

    if (row == 0) {
      KSelectRows(row) := io.KSelectTop
      Rows(row).io.QLoad_In := io.QLoad_In
      Rows(row).io.PSum_In := io.PSum_In
    } else {
      KSelectRows(row) := RegNext(KSelectRows(row - 1))
        .init(B(0))
        .setName(s"KSelectRow${row}Reg")
      Rows(row).io.QLoad_In := Rows(row - 1).io.QLoad_Out
      Rows(row).io.PSum_In := Rows(row - 1).io.PSum_Out
    }

    Rows(row).io.KSelect := KSelectRows(row)
  }

  io.PSum_Out := Rows(RowCount - 1).io.PSum_Out

}


object MSA_SA_INT8_Gen extends App {
  Config.setGenSubDir(s"/MSA/MSA_SA_INT8")
  Config.spinal.generateVerilog(
    MSA_SA_INT8(
      RowCount = 4,
      BlockCount = 4,
      PECount = 2
    )
  ).printRtl().mergeRTLSource()
}


// Compatibility entry point; both array configurations are tested in Testing/.
object MSA_SA_INT8_Sim {
  def main(args: Array[String]): Unit =
    SILENUS.Testing.TestCase.Test_MSA_SA_INT8.main(args)
}
