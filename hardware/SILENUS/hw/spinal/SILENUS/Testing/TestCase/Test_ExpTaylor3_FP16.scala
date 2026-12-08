package SILENUS.Testing.TestCase

import SILENUS.Config
import SILENUS.SFU.Exp.ExpTaylor3_FP16
import SILENUS.Testing.GoldenModels.ExpFP16Golden
import spinal.core.sim._

import scala.collection.mutable
import scala.language.reflectiveCalls


object Test_ExpTaylor3_FP16 {
  private val LatencyCycles = 3

  private case class Sample(inputBits: Int, label: String, knownBits: Option[Int] = None)
  private case class CheckedOutput(inputBits: Int, correct: Boolean, actualBits: Int,
                                    goldenBits: Int, actualValid: Boolean)

  // The 12 directed values from FPApprox.VS.SFU.ExpFP16SimBase, encoded as FP16
  // with round-to-nearest-even. Explicit bits keep the test self-contained.
  private val DirectedCases = Vector(
    Sample(0x9419, "x ~= -0.001"), Sample(0xa11f, "x ~= -0.01"),
    Sample(0xae66, "x ~= -0.1"),   Sample(0xb800, "x = -0.5"),
    Sample(0xbc00, "x = -1"),     Sample(0xc000, "x = -2"),
    Sample(0xc400, "x = -4"),     Sample(0xc800, "x = -8"),
    Sample(0xca00, "x = -12"),    Sample(0xcc00, "x = -16"),
    Sample(0xcc40, "x = -17"),    Sample(0xcc55, "x = -17.328125")
  )

  // All nine original special cases retain their independently specified bits.
  private val SpecialCases = Vector(
    Sample(0x0000, "+zero",           Some(0x3c00)),
    Sample(0x8000, "-zero",           Some(0x3c00)),
    Sample(0x3c00, "positive finite", Some(0x7e00)),
    Sample(0x7c00, "+infinity",       Some(0x7e00)),
    Sample(0xfc00, "-infinity",       Some(0x0000)),
    Sample(0x7e00, "quiet NaN",       Some(0x7e00)),
    Sample(0x7c01, "signaling NaN",   Some(0x7e00)),
    Sample(0xfe00, "negative NaN",    Some(0x7e00)),
    Sample(0xcc56, "zero cutoff",     Some(0x0000))
  )

  private val BoundaryCases = Vector(
    Sample(0x8001, "min negative subnorm"), Sample(0x83ff, "max negative subnorm"),
    Sample(0x8400, "min negative normal"),  Sample(0x8401, "next negative normal"),
    Sample(0xb98b, "near -ln(2), before"),  Sample(0xb98c, "near -ln(2)"),
    Sample(0xb98d, "near -ln(2), after"),   Sample(0xc8d9, "normal/subnorm, before"),
    Sample(0xc8da, "normal/subnorm, near"), Sample(0xc8db, "normal/subnorm, after"),
    Sample(0xcc54, "before zero cutoff"),  Sample(0xcc57, "after zero cutoff"),
    Sample(0x7bff, "max positive finite"), Sample(0xfbff, "min negative finite"),
    Sample(0x0001, "positive subnormal"),  Sample(0xfc01, "negative signaling NaN")
  )

  // All quarter-step inputs from 0 to -16 are exactly representable in FP16.
  // Normalize the integer quarter count directly; no floating-point encoder
  // or external conversion library is needed to construct these input bits.
  private def quarterInputBits(quarters: Int): Int = {
    require(quarters >= 0 && quarters <= 64)
    if (quarters == 0) 0x0000
    else {
      val leading = 31 - Integer.numberOfLeadingZeros(quarters)
      val significand = quarters << (10 - leading)
      0x8000 | ((leading + 13) << 10) | (significand & 0x03ff)
    }
  }

  private val CommonCases = (0 to 64).map { quarters =>
    val value = if (quarters == 0) 0.0 else -quarters / 4.0
    Sample(quarterInputBits(quarters), f"Common x=$value%.2f")
  }.toVector

  // Decode only for human-readable input/output values; checking uses bits.
  private def fp16Value(bits: Int): Double = {
    val negative = (bits & 0x8000) != 0
    val exponent = (bits >>> 10) & 0x1f
    val fraction = bits & 0x03ff
    val magnitude = if (exponent == 0) Math.scalb(fraction.toDouble, -24)
      else if (exponent == 31) { if (fraction == 0) Double.PositiveInfinity else Double.NaN }
      else Math.scalb(1.0 + fraction / 1024.0, exponent - 15)
    if (negative) -magnitude else magnitude
  }

  private def hex(bits: Int): String = f"0x$bits%04x"
  private def flag(value: Boolean): Int = if (value) 1 else 0
  private def valueAndBits(bits: Int): String = f"${fp16Value(bits)}%.8g / ${hex(bits)}"

  def main(args: Array[String]): Unit = runAll().requireSuccess()

  def runAll(): TestResult = TU.runModule("ExpTaylor3_FP16") { report =>
    TU.header("SFU Exp FP16: Q22 Taylor3", Seq(
      "Target" -> "Bit-for-bit alignment with the software model of the Q22 approximation.",
      "Equation" -> "exp(x) ~= 2^-n * ((1 - C1*r) + r^2*(C2 - C3*r)).",
      "Data Format" -> "FP16 input/output; Q24 range reduction, Q22 polynomial, round-to-nearest-even.",
      "Pipeline" -> "Three capture stages, II=1; input at edge t produces output at edge t+2.",
      "Common Inputs" -> "65 equally spaced inputs from 0 to -16, step -0.25; all inputs launch consecutively.",
      "Coverage" -> "Original numeric/special/boundary cases, common inputs and all 65536 FP16 encodings.",
      "Protocol" -> "Continuous traffic, bubbles, output hold, asynchronous reset and in-flight flush.",
      "Check" -> "OutValid and all 16 output bits; no numerical tolerance.",
      "Display" -> "17 common-input samples with values and bits; original checks and full sweep are grouped.",
      "Valid" -> "Vld D/G = DUT/Golden valid; every cycle checks valid delay and the output bits."
    ))

    Config.sim.workspaceName("ExpTaylor3_FP16").compile(ExpTaylor3_FP16()).doSim { dut =>
      SimTimeout(1000000)
      val pending = mutable.Queue.fill[Option[Sample]](LatencyCycles - 1)(None)
      var heldGolden = 0
      var cycle = 0

      val detailTable = new TU.ResultTable(Seq(
        "Cycle" -> 5, "[Case]" -> 23, "[Due Input]" -> 11,
        "[Vld D/G]" -> 9, "[DUT] FP16" -> 11, "[Golden] FP16" -> 13
      ), useColor = true)

      // Presentation rows summarize recorded cycle checks without adding any.
      def showGroup(table: TU.ResultTable, cells: Seq[Any], start: TestResult): Unit = {
        val end = report.result()
        val checked = end.checked - start.checked
        val failed = end.failed - start.failed
        require(checked > 0, "An input group must execute checks")
        table.row(cells :+ s"${checked - failed}/$checked", failed == 0)
      }

      def runCycle(stimulus: Option[Sample]): Option[CheckedOutput] = {
        dut.clockDomain.waitFallingEdge()
        dut.io.InValid #= stimulus.nonEmpty
        // Changing data during bubbles must not disturb the held output.
        dut.io.X_FP16 #= stimulus.fold(0x3c00 | (cycle & 0x03ff))(_.inputBits)
        dut.clockDomain.waitRisingEdge()
        sleep(1)

        pending.enqueue(stimulus)
        val due = pending.dequeue()
        val expectedValid = due.nonEmpty
        val golden = due.map(sample => ExpFP16Golden.evaluate(sample.inputBits)).getOrElse(heldGolden)
        val actualValid = dut.io.OutValid.toBoolean
        val actual = dut.io.Y_FP16.toInt
        val knownMatches = due.forall(sample => sample.knownBits.forall(_ == golden))
        val correct = actualValid == expectedValid && actual == golden && knownMatches

        if (!correct) detailTable.header()
        report.check(detailTable, Seq(cycle, due.fold("Bubble / hold")(_.label),
          due.fold("-")(sample => hex(sample.inputBits)), s"${flag(actualValid)}/${flag(expectedValid)}",
          hex(actual), hex(golden)), correct,
          Seq("Cycle" -> cycle, "Driven input" -> stimulus.fold("Bubble")(s => hex(s.inputBits)),
            "Due input" -> due.fold("None")(s => hex(s.inputBits)),
            "Expected valid" -> expectedValid, "Observed valid" -> actualValid,
            "Expected output" -> hex(golden), "Observed output" -> hex(actual),
            "Known special bits" -> due.flatMap(_.knownBits).map(hex).getOrElse("N/A")),
          showSuccess = false)

        // Hold expectations are derived from Golden, never from DUT outputs.
        heldGolden = golden
        cycle += 1
        due.map(sample => CheckedOutput(sample.inputBits, correct, actual, golden, actualValid))
      }

      def runBatch(samples: Seq[Sample]): Unit = {
        samples.foreach(sample => runCycle(Some(sample)))
        for (_ <- 1 until LatencyCycles) runCycle(None)
      }

      def checkReset(label: String): Unit = {
        val valid = dut.io.OutValid.toBoolean
        val actual = dut.io.Y_FP16.toInt
        val correct = !valid && actual == 0
        if (!correct) detailTable.header()
        report.check(detailTable, Seq(cycle, label, "-", s"${flag(valid)}/0", hex(actual), hex(0)),
          correct,
          Seq("Signal" -> "OutValid / Y_FP16", "Expected" -> "0 / 0x0000",
            "Observed" -> s"${flag(valid)} / ${hex(actual)}"), showSuccess = false)
      }

      TU.phase("Original Functional and Protocol Checks")
      val baselineTable = TU.table(Seq("[Scenario]" -> 43, "[Cycle Matched]" -> 16))
      var baselineStart = report.result()
      def finishBaseline(name: String): Unit = {
        showGroup(baselineTable, Seq(name), baselineStart)
        baselineStart = report.result()
      }

      dut.io.InValid #= false
      dut.io.X_FP16 #= 0
      dut.clockDomain.forkStimulus(10)
      dut.clockDomain.assertReset()
      sleep(1)
      checkReset("Reset asserted")
      dut.clockDomain.waitRisingEdge(2)
      dut.clockDomain.waitFallingEdge()
      dut.clockDomain.deassertReset()
      dut.clockDomain.waitRisingEdge()
      sleep(1)
      checkReset("Reset released")
      finishBaseline("Initial reset")

      runBatch(DirectedCases)
      finishBaseline("Directed numeric cases")
      runBatch(SpecialCases)
      finishBaseline("Special cases")
      runBatch(BoundaryCases)
      finishBaseline("Boundary cases")

      val traffic = Vector(
        Some(Sample(0xb800, "Burst: -0.5")), Some(Sample(0xc000, "Burst: -2")), None,
        Some(Sample(0xc800, "After bubble: -8")), None, None,
        Some(Sample(0xbc00, "Burst: -1")), Some(Sample(0xc400, "Burst: -4")),
        Some(Sample(0xca00, "Burst: -12")), None, None, None
      )
      traffic.foreach(stimulus => runCycle(stimulus))
      finishBaseline("Continuous traffic, bubbles and output hold")

      // Both inputs are still in flight: neither has reached the third edge.
      runCycle(Some(Sample(0xae66, "Flushed: -0.1")))
      runCycle(Some(Sample(0xcc40, "Flushed: -17")))
      dut.clockDomain.waitFallingEdge()
      sleep(1)
      dut.io.InValid #= false
      dut.clockDomain.assertReset()
      sleep(1)
      checkReset("In-flight reset")
      pending.clear()
      pending ++= Seq.fill[Option[Sample]](LatencyCycles - 1)(None)
      heldGolden = 0
      dut.clockDomain.waitRisingEdge(2)
      dut.clockDomain.waitFallingEdge()
      dut.clockDomain.deassertReset()
      dut.clockDomain.waitRisingEdge()
      sleep(1)
      checkReset("Reset released")
      for (_ <- 0 until LatencyCycles) runCycle(None)
      runBatch(Vector(Sample(0xc400, "Restart: -4"), Sample(0xb800, "Restart: -0.5"),
        Sample(0xc000, "Restart: -2")))
      finishBaseline("In-flight reset, flush and restart")

      TU.phase("Common Exp Inputs: 0 to -16 in Steps of -0.25")
      println("    Check : All 65 inputs are compared bit for bit; display every fourth sample (0, -1, ..., -16).")
      val commonStart = report.result()
      val previews = Vector.newBuilder[(Seq[Any], Boolean)]
      var commonChecked = 0
      var commonMatched = 0

      def collectCommon(output: Option[CheckedOutput]): Unit = output.foreach { result =>
        require(result.inputBits == CommonCases(commonChecked).inputBits, "Common input scoreboard order changed")
        if (result.correct) commonMatched += 1
        if (commonChecked % 4 == 0) {
          previews += ((Seq(f"${fp16Value(result.inputBits)}%.2f", hex(result.inputBits),
            valueAndBits(result.actualBits), valueAndBits(result.goldenBits), s"${flag(result.actualValid)}/1"),
            result.correct))
        }
        commonChecked += 1
      }

      CommonCases.foreach(sample => collectCommon(runCycle(Some(sample))))
      for (_ <- 1 until LatencyCycles) collectCommon(runCycle(None))
      require(commonChecked == CommonCases.length, s"Checked only $commonChecked common inputs")
      val commonTable = TU.table(Seq("[Input x]" -> 10, "[Input FP16]" -> 13,
        "[DUT] Value / FP16" -> 26, "[Golden] Value / FP16" -> 26, "[Vld D/G]" -> 9))
      previews.result().foreach { case (cells, correct) => commonTable.row(cells, correct) }
      val commonSummary = TU.table(Seq("[Input Range]" -> 20, "[Step]" -> 9,
        "[Input Matched]" -> 17, "[Cycle Matched]" -> 17))
      showGroup(commonSummary, Seq("0.00 to -16.00", "-0.25", s"$commonMatched/$commonChecked"), commonStart)

      TU.phase("Full FP16 Check: All 65536 Input Encodings")
      val sweepStart = report.result()
      var checkedInputs = 0
      var matchedInputs = 0

      def collect(output: Option[CheckedOutput]): Unit = output.foreach { result =>
        // The fixed-length drive/drain schedule also prevents a missing valid
        // from hanging the sweep. Such a cycle is recorded as a failed check.
        require(result.inputBits == checkedInputs, "Sweep scoreboard order changed")
        checkedInputs += 1
        if (result.correct) matchedInputs += 1
      }

      for (input <- 0 to 0xffff)
        collect(runCycle(Some(Sample(input, "Full FP16 check"))))
      for (_ <- 1 until LatencyCycles)
        collect(runCycle(None))
      require(checkedInputs == 65536, s"Sweep checked only $checkedInputs inputs")
      val sweepSummary = TU.table(Seq("[Input Range]" -> 21, "[Input Matched]" -> 19, "[Cycle Matched]" -> 19))
      showGroup(sweepSummary, Seq("0x0000 ~ 0xffff", s"$matchedInputs/$checkedInputs"), sweepStart)
    }
  }
}
