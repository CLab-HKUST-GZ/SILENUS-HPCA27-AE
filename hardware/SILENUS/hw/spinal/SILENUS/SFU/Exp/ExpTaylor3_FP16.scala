package SILENUS.SFU.Exp

import spinal.core._
import spinal.core.sim._
import SILENUS.Config
import scala.language.postfixOps


case class exp_fp16_taylor3_estrin3_q22() extends BlackBox {
  setDefinitionName("exp_fp16_taylor3_estrin3_param")
  addGeneric("FRAC_W", 22)

  val io = new Bundle {
    val clk       = in  Bool()
    val rst_n     = in  Bool()
    val in_valid  = in  Bool()
    val x_fp16    = in  Bits(16 bits)
    val out_valid = out Bool()
    val y_fp16    = out Bits(16 bits)
  }
  noIoPrefix()

  private val rtlDir = "hw/spinal/SILENUS/BlackBoxImport/SFU"

  addRTLPath(s"$rtlDir/exp_fp16_taylor3_estrin3_param.v")
  addRTLPath(s"$rtlDir/exp_fp16_range_reduce_v2.v")
  addRTLPath(s"$rtlDir/exp_taylor3_r_q24_to_q_param.v")
  addRTLPath(s"$rtlDir/exp_taylor3_estrin_stage1_pipe_param.v")
  addRTLPath(s"$rtlDir/exp_taylor3_finalize_fp16_param.v")

  mapClockDomain(
    clock = io.clk,
    reset = io.rst_n,
    resetActiveLevel = LOW
  )
}


case class ExpTaylor3_FP16() extends Component {
  setDefinitionName("ExpTaylor3_FP16")

  val io = new Bundle {
    val InValid  = in  Bool()
    val X_FP16   = in  Bits(16 bits)
    val OutValid = out Bool()
    val Y_FP16   = out Bits(16 bits)
  }
  noIoPrefix()

  val Exp = new exp_fp16_taylor3_estrin3_q22()
  Exp.io.x_fp16 := io.X_FP16
  Exp.io.in_valid := io.InValid
  io.OutValid := Exp.io.out_valid
  io.Y_FP16 := Exp.io.y_fp16
}


object ExpTaylor3_FP16_Gen extends App {
  Config.setGenSubDir("/SFU/Exp/ExpTaylor3_FP16/")
  Config.spinal
    .generateVerilog(ExpTaylor3_FP16())
    .printRtl()
    .mergeRTLSource()
}
