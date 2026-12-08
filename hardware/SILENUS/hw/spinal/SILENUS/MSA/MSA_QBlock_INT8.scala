package SILENUS.MSA

import spinal.core._
import spinal.core.sim._
import SILENUS.Config
import scala.language.postfixOps


case class MSA_QBlock_INT8(
                            PECount  : Int = 16,
                            DataWidth: Int = 8,
                            AccuWidth: Int = 32,
                          ) extends Component {

  val io = new Bundle {
    val QLoad_In    = in  Vec(SInt(DataWidth bits), PECount)
    val QLoad_Out   = out Vec(SInt(DataWidth bits), PECount)
    val QBankSel    = in  Bool()
    val QLoadEn     = in  Bool()

    val KChain_In   = in  SInt(DataWidth bits)
    val KChain_Out  = out SInt(DataWidth bits)
    val KBypass_In  = in  SInt(DataWidth bits)
    val KBypass_Out = out SInt(DataWidth bits)
    val KSelect     = in  Bool()

    val PSum_In     = in  Vec(SInt(AccuWidth bits), PECount)
    val PSum_Out    = out Vec(SInt(AccuWidth bits), PECount)
  }
  noIoPrefix()


  // * PE Array
  val PEs = Array.fill(PECount)(
    MSA_PE_INT8(
      DataWidth = DataWidth,
      AccuWidth = AccuWidth
    )
  )


  // * Parallel Q Load and PSum Lanes
  for (i <- 0 until PECount) {
    PEs(i).io.QLoad_In := io.QLoad_In(i)
    io.QLoad_Out(i) := PEs(i).io.QLoad_Out

    PEs(i).io.QBankSel := io.QBankSel
    PEs(i).io.QLoadEn := io.QLoadEn

    PEs(i).io.PSum_In := io.PSum_In(i)
    io.PSum_Out(i) := PEs(i).io.PSum_Out
  }


  // * K Input Selection
  val KSelected = Mux(io.KSelect, io.KBypass_In, io.KChain_In)


  // * Horizontal K Chain
  for (i <- 0 until PECount) {
    if (i == 0) {
      PEs(i).io.K_In := KSelected
    } else {
      PEs(i).io.K_In := PEs(i - 1).io.K_Out
    }
  }

  io.KChain_Out := PEs(PECount - 1).io.K_Out


  // * Block-Level K Bypass Pipeline
  val KBypassReg = Reg(SInt(DataWidth bits)).init(S(0, DataWidth bits))
  KBypassReg := io.KBypass_In

  io.KBypass_Out := KBypassReg

}


object MSA_QBlock_INT8_Gen extends App {
  Config.setGenSubDir(s"/MSA/MSA_QBlock_INT8")
  Config.spinal.generateVerilog(MSA_QBlock_INT8()).printRtl().mergeRTLSource()
}


// Compatibility entry point; PE, QBlock and Row cases are combined in Testing/.
object MSA_QBlock_INT8_Sim {
  def main(args: Array[String]): Unit =
    SILENUS.Testing.TestCase.Test_MSA_Row_INT8.main(args)
}
