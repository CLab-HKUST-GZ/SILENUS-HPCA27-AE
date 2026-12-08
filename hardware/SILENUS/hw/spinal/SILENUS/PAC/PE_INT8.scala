package SILENUS.PAC

import spinal.core._
import spinal.core.sim._
import SILENUS.Config
import scala.language.postfixOps


case class PE_INT8(
                   DataWidth: Int = 8,
                   AccuWidth: Int = 32,
                   IdxWidth : Int = 17,
                 ) extends Component {

  val io = new Bundle {
    val A_Idx             = in  Bits(IdxWidth bits)
    val A                 = in  SInt(DataWidth bits)
    val B                 = in  SInt(DataWidth bits)
    val C                 = in  SInt(AccuWidth bits)
    val Chain_Acc_In      = in  SInt(AccuWidth bits)
    val Chain_Acc_Out     = out SInt(AccuWidth bits)
    val Loop_Acc_Out      = out SInt(AccuWidth bits)
    val Sum_Vld           = out Bool()
    val Chain_Max_Idx_In  = in  Bits(IdxWidth bits)
    val Chain_Max_Pld_In  = in  SInt(DataWidth bits)
    val Chain_Max_Idx_Out = out Bits(IdxWidth bits)
    val Chain_Max_Pld_Out = out SInt(DataWidth bits)
    val Loop_Max_Idx_Out  = out Bits(IdxWidth bits)
    val Loop_Max_Pld_Out  = out SInt(DataWidth bits)

    val CntEnb            = in  Bool()
    val Clear_Acc         = in  Bool()
    val Clear_Max         = in  Bool()
    val Sel_Accu_Mux_C    = in  Bool()
    val Sel_Accu_Mux_Acc  = in  Bool()
    val Sel_Cmpr_Mux_A    = in  Bool()
    val Sel_Cmpr_Mux_Loop = in  Bool()
    val Sel_Chain_Mux_Max = in  Bool()
  }
  noIoPrefix()


  // * Signed INT8 Multiplier
  val Product = io.A * io.B
  val ProductExtended = Product.resize(AccuWidth)


  // * Accumulator Source Selection and Signed INT32 Adder
  val RegAcc = Reg(SInt(AccuWidth bits)).init(S(0, AccuWidth bits))
  val Cnt = Reg(UInt(5 bits)).init(0)
  val CntFull = Cnt === U(16)

  val Acc_Restart = CntFull & io.CntEnb
  val Acc_Hold = CntFull & !io.CntEnb
  val Acc_Base = Mux(Acc_Restart, S(0, AccuWidth bits), RegAcc)
  val Add_Mux_Acc = Mux(io.Sel_Accu_Mux_Acc, io.Chain_Acc_In, Acc_Base)
  val Add_Mux_C = Mux(io.Sel_Accu_Mux_C, io.C, Add_Mux_Acc)

  val Sum = (Add_Mux_C + ProductExtended).resize(AccuWidth)


  // * Counter for 16-Input Local Accumulation
  val CntToZero = io.Clear_Acc | (CntFull & !io.CntEnb)
  val CntToOne = io.CntEnb & ((Cnt === U(0)) | CntFull)
  val CntIncr = (Cnt > U(0)) & !CntFull

  when(CntToZero) {
    Cnt := U(0, 5 bits)
  } elsewhen(CntToOne) {
    Cnt := U(1, 5 bits)
  } elsewhen(CntIncr) {
    Cnt := Cnt + U(1)
  }

  when(io.Clear_Acc) {
    RegAcc := S(0, AccuWidth bits)
  } elsewhen(!Acc_Hold) {
    RegAcc := Sum
  }


  // * Signed INT8 Comparator
  val RegMax_Pld = Reg(SInt(DataWidth bits)).init(S(0, DataWidth bits))
  val RegMax_Idx = Reg(Bits(IdxWidth bits)).init(B(0))

  val Cmpr_Mux_A_Pld = Mux(io.Sel_Cmpr_Mux_A, io.A, io.Chain_Max_Pld_In)
  val Cmpr_Mux_A_Idx = Mux(io.Sel_Cmpr_Mux_A, io.A_Idx, io.Chain_Max_Idx_In)
  val Cmpr_Mux_Loop_Pld = Mux(io.Sel_Cmpr_Mux_Loop, RegMax_Pld, io.Chain_Max_Pld_In)
  val Cmpr_Mux_Loop_Idx = Mux(io.Sel_Cmpr_Mux_Loop, RegMax_Idx, io.Chain_Max_Idx_In)

  val A_geq_B = Cmpr_Mux_A_Pld >= Cmpr_Mux_Loop_Pld
  val Cmpr_Max_Pld = Mux(A_geq_B, Cmpr_Mux_A_Pld, Cmpr_Mux_Loop_Pld)
  val Cmpr_Max_Idx = Mux(A_geq_B, Cmpr_Mux_A_Idx, Cmpr_Mux_Loop_Idx)
  val Cmpr_Min_Pld = Mux(A_geq_B, Cmpr_Mux_Loop_Pld, Cmpr_Mux_A_Pld)
  val Cmpr_Min_Idx = Mux(A_geq_B, Cmpr_Mux_Loop_Idx, Cmpr_Mux_A_Idx)

  when(io.Clear_Max) {
    RegMax_Pld := S(0, DataWidth bits)
    RegMax_Idx := B(0, IdxWidth bits)
  } otherwise {
    RegMax_Pld := Cmpr_Max_Pld
    RegMax_Idx := Cmpr_Max_Idx
  }


  // * Outputs
  val Loop_Acc_Mean = (RegAcc >> 4).resize(AccuWidth)

  io.Chain_Acc_Out := RegAcc
  io.Loop_Acc_Out := Mux(CntFull, Loop_Acc_Mean, RegAcc)
  io.Sum_Vld := CntFull

  io.Loop_Max_Pld_Out := RegMax_Pld
  io.Loop_Max_Idx_Out := RegMax_Idx
  io.Chain_Max_Pld_Out := Mux(io.Sel_Chain_Mux_Max, RegMax_Pld, Cmpr_Min_Pld)
  io.Chain_Max_Idx_Out := Mux(io.Sel_Chain_Mux_Max, RegMax_Idx, Cmpr_Min_Idx)

}


object PE_INT8_Gen extends App {
  Config.setGenSubDir(s"/PAC/PE_INT8")
  Config.spinal.generateVerilog(PE_INT8()).printRtl().mergeRTLSource()
}


// Compatibility entry point; the functional test is maintained in Testing/.
object PE_INT8_Sim {
  def main(args: Array[String]): Unit =
    SILENUS.Testing.TestCase.Test_PAC_PE_INT8.main(args)
}
