package SILENUS.MSA

import spinal.core._
import spinal.core.sim._
import SILENUS.Config
import scala.language.postfixOps


case class MSA_PE_INT8(
                        DataWidth: Int = 8,
                        AccuWidth: Int = 32,
                      ) extends Component {

  val io = new Bundle {
    val QLoad_In  = in  SInt(DataWidth bits)    // From the PE above
    val QLoad_Out = out SInt(DataWidth bits)    // To the PE below
    val QBankSel  = in Bool()                   // 0: compute bank0/load bank1; 1: compute bank1/load bank0
    val QLoadEn   = in Bool()

    val K_In      = in  SInt(DataWidth bits)    // From the PE on the left
    val K_Out     = out SInt(DataWidth bits)    // To the PE on the right

    val PSum_In   = in  SInt(AccuWidth bits)    // From the PE above
    val PSum_Out  = out SInt(AccuWidth bits)    // To the PE below
  }
  noIoPrefix()


  // * Q Double Buffer and Systolic Load
  val QBank0 = Reg(SInt(DataWidth bits)).init(S(0, DataWidth bits))
  val QBank1 = Reg(SInt(DataWidth bits)).init(S(0, DataWidth bits))

  when(io.QLoadEn) {
    when(io.QBankSel) {
      QBank0 := io.QLoad_In
    } otherwise {
      QBank1 := io.QLoad_In
    }
  }

  val QCompute = Mux(io.QBankSel, QBank1, QBank0)
  val QForward = Mux(io.QBankSel, QBank0, QBank1)

  io.QLoad_Out := QForward


  // * Systolic Pipeline Regs
  val KReg = Reg(SInt(DataWidth bits)).init(S(0, DataWidth bits))
  val PSumReg = Reg(SInt(AccuWidth bits)).init(S(0, AccuWidth bits))

  KReg := io.K_In
  PSumReg := io.PSum_In


  // * Signed Integer MAC
  val Product = QCompute * KReg
  val ProductExtended = Product.resize(AccuWidth)
  val Sum = (PSumReg + ProductExtended).resize(AccuWidth)


  // * Outputs
  io.K_Out := KReg
  io.PSum_Out := Sum

}


object MSA_PE_INT8_Gen extends App {
  Config.setGenSubDir(s"/MSA/MSA_PE_INT8")
  Config.spinal.generateVerilog(MSA_PE_INT8()).printRtl().mergeRTLSource()
}


// Compatibility entry point; PE, QBlock and Row cases are combined in Testing/.
object MSA_PE_INT8_Sim {
  def main(args: Array[String]): Unit =
    SILENUS.Testing.TestCase.Test_MSA_Row_INT8.main(args)
}
