package SILENUS.Testing.TestCase

import spinal.core.sim._
import SILENUS.Config
import SILENUS.PAC.PE_INT8
import SILENUS.Testing.GoldenModels.INT8Golden
import scala.language.reflectiveCalls


object Test_PAC_PE_INT8 {

  private case class VerticalCase(index: Int, a: Int, sum: Int, maxValue: Int, maxIndex: Int)
  private case class SlashCase(
                                index: Int, a: Int, chainSum: Int,
                                chainMaxIndex: Int, chainMaxValue: Int,
                                sum: Int, maxValue: Int, maxIndex: Int,
                              )
  private case class TopKCase(
                               index: Int, value: Int, keptValue: Int, keptIndex: Int,
                               forwardValue: Int, forwardIndex: Int,
                             )
  private case class MacCase(a: Int, b: Int, base: Int, sum: Int)
  private case class MeanCheck(inputCount: Int, sum: Int, mean: Int)

  // Original PE_INT8_Sim vectors and phase boundaries, followed by common cases.
  private val ModeCycle = 24
  private val Mode5Cycle = 42
  private val Mode1Start = 10
  private val Mode2Start = Mode1Start + ModeCycle
  private val Mode3Start = Mode2Start + ModeCycle
  private val Mode4Start = Mode3Start + ModeCycle
  private val Mode5Start = Mode4Start + ModeCycle
  private val Mode6Start = Mode5Start + Mode5Cycle
  private val SimCycle = Mode6Start + ModeCycle + 10

  private val Mode1TestCases = List(
    VerticalCase(0,    5,    5,   5, 0),
    VerticalCase(1,   -3,    2,   5, 0),
    VerticalCase(2,   12,   14,  12, 2),
    VerticalCase(3,   12,   26,  12, 3),
    VerticalCase(4, -128, -102,  12, 3),
    VerticalCase(5,  127,   25, 127, 5),
    VerticalCase(6,    0,   25, 127, 5),
    VerticalCase(7,   -1,   24, 127, 5)
  )

  private val Mode2TestCases = List(
    SlashCase(10,    5,  100, 20,    2,  105,    5, 10),
    SlashCase(11,   -7, -100, 21,    3, -107,    3, 21),
    SlashCase(12,  127,    1, 22,  127,  128,  127, 12),
    SlashCase(13, -128,  200, 23, -127,   72, -127, 23),
    SlashCase(14,    0,   -5, 24,    0,   -5,    0, 14),
    SlashCase(15,   64,  -64, 25,   65,    0,   65, 25)
  )

  private val Mode3TestCases = List(
    TopKCase(30,   20,  20, 30,    0,  0),
    TopKCase(31,   -5,  20, 30,   -5, 31),
    TopKCase(32,   50,  50, 32,   20, 30),
    TopKCase(33,   50,  50, 33,   50, 32),
    TopKCase(34, -128,  50, 33, -128, 34),
    TopKCase(35,  127, 127, 35,   50, 33)
  )

  private val Mode4TestCases = List(
    MacCase(   2,    3,     1,      7),
    MacCase(  -2,    3,     1,     -5),
    MacCase(   4,   -5,    10,    -10),
    MacCase(-128, -128,     0,  16384),
    MacCase( 127,  127,  -100,  16029),
    MacCase(-128,  127,   100, -16156),
    MacCase(   0,   -7,    -3,     -3),
    MacCase(  64,  -64,  4096,      0)
  )

  private val Mode5TestCases = List(
    -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 64, 75,
     5,  4,  3,  2,  1, 0,-1,-2,-3,-4,-5,-6,-7,-8,-64,-75
  )

  private val Mode5CheckCases = List(
    MeanCheck(16,  160,  10),
    MeanCheck(32, -160, -10)
  )

  private val Mode6TestCases = List(
    MacCase(   2,    3,     1,      7),
    MacCase(  -2,    3,     1,     -5),
    MacCase(-128, -128,    -1,  16383),
    MacCase( 127, -128,   100, -16156),
    MacCase(-128,  127,  -100, -16356),
    MacCase(  64,   64, -4096,      0),
    MacCase(   0,  127,    55,     55),
    MacCase(  -1,   -1,    -1,      0)
  )

  private val CommonOperands = Vector(-16, -8, -1, 0, 1, 8, 16)
  private val CommonBases = Vector(-32, 0, 32)
  private case class InputSequence(name: String, values: Vector[Int])
  private val CommonSequences = Vector(
    InputSequence("Positive", Vector(2, 4, 6, 8, 10, 12, 14, 16)),
    InputSequence("Mixed signs", Vector(-8, 4, -2, 1, 0, 3, -1, 6)),
    InputSequence("Increasing", Vector(-8, -4, -2, 0, 2, 4, 6, 8)),
    InputSequence("Unordered", Vector(3, -1, 6, 0, -4, 12, 2, 5))
  )
  private val MeanSequences = Vector(
    InputSequence("Positive", (1 to 16).toVector),
    InputSequence("Negative", (1 to 16).map(-_).toVector),
    InputSequence("Mixed signs", Vector.fill(2)(Vector(-8, 4, -2, 12, 0, 6, -4, 16)).flatten),
    InputSequence("Unordered", Vector.fill(2)(Vector(6, -2, 12, 0, -8, 16, 4, 10)).flatten)
  )

  private def pair(value: Int, index: Int): String = s"$value@$index"
  private def vector(values: Seq[Int]): String = values.mkString("[", ",", "]")

  def main(args: Array[String]): Unit = runAll().requireSuccess()

  def runAll(): TestResult = TU.runModule("PAC_PE_INT8") { report =>
    TU.header("PAC PE INT8: Six Functional Modes", Seq(
      "Target" -> "Accumulation, max/index, compare-and-forward and multiply-add.",
      "Data Format" -> "Signed INT8 operands, INT32 accumulation and 17-bit indices.",
      "Execution" -> "Original checks and common input batches run in one continuous simulation.",
      "Timing" -> "Top-K forwarding is checked before the edge; stored results after the edge.",
      "Notation" -> "A value@index pair identifies a score and its associated index.",
      "MAC Grid" -> s"A/B=${vector(CommonOperands)}, Base=${vector(CommonBases)}; 147 combinations per MAC mode.",
      "Sequences" -> "Four 8-input streams for accumulation/comparison; four consecutive 16-input mean blocks.",
      "Display" -> "One row per input group, with actual DUT/Golden examples and checked/matched counts.",
      "Coverage" -> "84 baseline records plus common input checks; failures always print individual details."
    ))

    Config.sim.compile { PE_INT8() }.doSim { dut =>
      // Leave time for pre-edge forwarding checks and post-edge settling.
      dut.clockDomain.forkStimulus(10)
      var table: Option[TU.ResultTable] = None

      def check(t: TU.ResultTable, cells: => Seq[Any], correct: Boolean,
                details: => Seq[(String, Any)] = Seq.empty): Unit = {
        if (!correct) t.header()
        report.check(t, cells, correct, details, showSuccess = false)
      }

      // Display rows summarize checks already recorded; they add no records.
      def showGroup(t: TU.ResultTable, cells: Seq[Any], start: TestResult): Unit = {
        val end = report.result()
        val checked = end.checked - start.checked
        val failed = end.failed - start.failed
        require(checked > 0, "An input group must execute checks")
        t.row(cells :+ s"${checked - failed}/$checked", failed == 0)
      }

      TU.phase("Original Functional Checks")
      val baselineTable = TU.table(Seq("[Mode]" -> 31, "[Matched]" -> 11))
      var baselineMode = ""
      var baselineStart = report.result()

      def beginBaseline(title: String, columns: Seq[(String, Int)]): Unit = {
        if (baselineMode.nonEmpty) showGroup(baselineTable, Seq(baselineMode), baselineStart)
        baselineMode = title
        baselineStart = report.result()
        table = Some(new TU.ResultTable(columns, useColor = true))
      }

      val MacColumns = Seq("Cycle" -> 5, "[Input] A * B + Base" -> 31,
        "[DUT] Acc" -> 14, "[Golden] Acc" -> 14)

      for (clk <- 0 until SimCycle) {
        if (clk == Mode1Start) {
          beginBaseline("Vertical Sum",
            Seq("Cycle" -> 5, "[Input] A@index" -> 19,
              "[DUT] Acc / Max@index" -> 26, "[Golden] Acc / Max@index" -> 26))
        } else if (clk == Mode2Start) {
          beginBaseline("Slash Sum",
            Seq("Cycle" -> 5, "[Input] A, ChainAcc, ChainMax" -> 39,
              "[DUT] Acc / Max@index" -> 26, "[Golden] Acc / Max@index" -> 26))
        } else if (clk == Mode3Start) {
          beginBaseline("Top-K PE: Compare and Forward",
            Seq("Cycle" -> 5, "Sample" -> 9, "[Input] Candidate" -> 19,
              "[DUT] value@index" -> 20, "[Golden] value@index" -> 20))
        } else if (clk == Mode4Start) {
          beginBaseline("Q-K MAC", MacColumns)
        } else if (clk == Mode5Start) {
          beginBaseline("Block Mean",
            Seq("Cycle" -> 5, "[Input]" -> 18,
              "[DUT] Sum / Loop / Vld" -> 27, "[Golden] Sum / Loop / Vld" -> 27))
        } else if (clk == Mode6Start) {
          beginBaseline("Polynomial MAC", MacColumns)
        }

        // Default stimulus and mode controls match the original continuous run.
        dut.io.A_Idx #= 0
        dut.io.A #= 0
        dut.io.B #= 0
        dut.io.C #= 0
        dut.io.Chain_Acc_In #= 0
        dut.io.Chain_Max_Idx_In #= 0
        dut.io.Chain_Max_Pld_In #= 0
        dut.io.Clear_Acc #= false
        dut.io.Clear_Max #= false
        dut.io.CntEnb #= false
        dut.io.Sel_Accu_Mux_C #= false
        dut.io.Sel_Accu_Mux_Acc #= false
        dut.io.Sel_Cmpr_Mux_A #= false
        dut.io.Sel_Cmpr_Mux_Loop #= false
        dut.io.Sel_Chain_Mux_Max #= false

        val verticalCase = Mode1TestCases.lift(clk - Mode1Start)
        val slashCase = Mode2TestCases.lift(clk - Mode2Start)
        val topKCase = Mode3TestCases.lift(clk - Mode3Start - 1)
        val qkCase = Mode4TestCases.lift(clk - Mode4Start)
        val polynomialCase = Mode6TestCases.lift(clk - Mode6Start)

        if (clk >= Mode1Start && clk < Mode2Start) {
          dut.io.Sel_Cmpr_Mux_A #= true
          dut.io.Sel_Cmpr_Mux_Loop #= true
          verticalCase.foreach { c =>
            dut.io.A_Idx #= c.index
            dut.io.A #= c.a
            dut.io.B #= 1
          }
        } else if (clk >= Mode2Start && clk < Mode3Start) {
          dut.io.Sel_Accu_Mux_Acc #= true
          dut.io.Sel_Cmpr_Mux_A #= true
          dut.io.Sel_Chain_Mux_Max #= true
          slashCase.foreach { c =>
            dut.io.A_Idx #= c.index
            dut.io.A #= c.a
            dut.io.B #= 1
            dut.io.Chain_Acc_In #= c.chainSum
            dut.io.Chain_Max_Idx_In #= c.chainMaxIndex
            dut.io.Chain_Max_Pld_In #= c.chainMaxValue
          }
        } else if (clk >= Mode3Start && clk < Mode4Start) {
          dut.io.Sel_Cmpr_Mux_Loop #= true
          dut.io.Clear_Max #= (clk == Mode3Start)
          topKCase.foreach { c =>
            dut.io.Chain_Max_Idx_In #= c.index
            dut.io.Chain_Max_Pld_In #= c.value
          }
        } else if (clk >= Mode4Start && clk < Mode5Start) {
          dut.io.Sel_Accu_Mux_Acc #= true
          qkCase.foreach { c =>
            dut.io.A #= c.a
            dut.io.B #= c.b
            dut.io.Chain_Acc_In #= c.base
          }
        } else if (clk >= Mode5Start && clk < Mode6Start) {
          dut.io.Clear_Acc #= (clk == Mode5Start)
          Mode5TestCases.lift(clk - Mode5Start - 1).foreach { a =>
            dut.io.CntEnb #= true
            dut.io.A #= a
            dut.io.B #= 1
          }
        } else if (clk >= Mode6Start && clk < Mode6Start + ModeCycle) {
          dut.io.Sel_Accu_Mux_C #= true
          polynomialCase.foreach { c =>
            dut.io.A #= c.a
            dut.io.B #= c.b
            dut.io.C #= c.base
          }
        }

        // Preserve the original pre-edge check of the combinational min path.
        sleep(1)
        topKCase.foreach { c =>
          val value = dut.io.Chain_Max_Pld_Out.toInt
          val index = dut.io.Chain_Max_Idx_Out.toInt
          check(table.get,
            Seq(clk, "Before", pair(c.value, c.index), pair(value, index), pair(c.forwardValue, c.forwardIndex)),
            value == c.forwardValue && index == c.forwardIndex,
            Seq("Cycle / sample" -> s"$clk / before edge",
              "Chain_Max_Pld_Out" -> s"expected=${c.forwardValue}, observed=$value",
              "Chain_Max_Idx_Out" -> s"expected=${c.forwardIndex}, observed=$index"))
        }

        dut.clockDomain.waitRisingEdge()
        sleep(1)

        verticalCase.foreach { c =>
          val sum = dut.io.Loop_Acc_Out.toInt
          val max = dut.io.Loop_Max_Pld_Out.toInt
          val index = dut.io.Loop_Max_Idx_Out.toInt
          check(table.get,
            Seq(clk, pair(c.a, c.index), s"$sum / ${pair(max, index)}", s"${c.sum} / ${pair(c.maxValue, c.maxIndex)}"),
            sum == c.sum && max == c.maxValue && index == c.maxIndex,
            Seq("Cycle" -> clk,
              "Loop_Acc_Out" -> s"expected=${c.sum}, observed=$sum",
              "Loop_Max_Pld_Out" -> s"expected=${c.maxValue}, observed=$max",
              "Loop_Max_Idx_Out" -> s"expected=${c.maxIndex}, observed=$index"))
        }

        slashCase.foreach { c =>
          val sum = dut.io.Chain_Acc_Out.toInt
          val max = dut.io.Loop_Max_Pld_Out.toInt
          val index = dut.io.Loop_Max_Idx_Out.toInt
          val chainMax = dut.io.Chain_Max_Pld_Out.toInt
          val chainIndex = dut.io.Chain_Max_Idx_Out.toInt
          check(table.get,
            Seq(clk, s"${pair(c.a, c.index)}, ${c.chainSum}, ${pair(c.chainMaxValue, c.chainMaxIndex)}",
              s"$sum / ${pair(max, index)}", s"${c.sum} / ${pair(c.maxValue, c.maxIndex)}"),
            sum == c.sum && max == c.maxValue && index == c.maxIndex &&
              chainMax == c.maxValue && chainIndex == c.maxIndex,
            Seq("Cycle" -> clk,
              "Chain_Acc_Out" -> s"expected=${c.sum}, observed=$sum",
              "Loop_Max" -> s"expected=${pair(c.maxValue, c.maxIndex)}, observed=${pair(max, index)}",
              "Chain_Max" -> s"expected=${pair(c.maxValue, c.maxIndex)}, observed=${pair(chainMax, chainIndex)}"))
        }

        topKCase.foreach { c =>
          val value = dut.io.Loop_Max_Pld_Out.toInt
          val index = dut.io.Loop_Max_Idx_Out.toInt
          check(table.get,
            Seq(clk, "After", pair(c.value, c.index), pair(value, index), pair(c.keptValue, c.keptIndex)),
            value == c.keptValue && index == c.keptIndex,
            Seq("Cycle / sample" -> s"$clk / after edge",
              "Loop_Max_Pld_Out" -> s"expected=${c.keptValue}, observed=$value",
              "Loop_Max_Idx_Out" -> s"expected=${c.keptIndex}, observed=$index"))
        }

        // Both MAC modes retain the original literal expected sums.
        qkCase.orElse(polynomialCase).foreach { c =>
          val sum = dut.io.Chain_Acc_Out.toBigInt
          val golden = INT8Golden.mac(c.a, c.b, BigInt(c.base))
          check(table.get, Seq(clk, s"${c.a} * ${c.b} + ${c.base}", sum, c.sum),
            sum == c.sum && golden == c.sum,
            Seq("Cycle" -> clk, "Chain_Acc_Out" -> s"expected=${c.sum}, observed=$sum",
              "Software MAC" -> golden))
        }

        if (clk >= Mode5Start && clk < Mode6Start) {
          val elapsed = clk - Mode5Start
          val processed = math.min(elapsed, Mode5TestCases.length)
          val blockStart = if (processed == 0) 0 else ((processed - 1) / 16) * 16
          val partialBlock = Mode5TestCases.slice(blockStart, processed)
          val partialSum = partialBlock.foldLeft(BigInt(0))((sum, a) => sum + a)
          val completion = Mode5CheckCases.find(_.inputCount == elapsed)
          val expectedSum = completion.map(c => BigInt(c.sum)).getOrElse(partialSum)
          val expectedValid = completion.nonEmpty
          val expectedLoop = completion.map(c => BigInt(c.mean)).getOrElse(expectedSum)

          val sum = dut.io.Chain_Acc_Out.toBigInt
          val loop = dut.io.Loop_Acc_Out.toBigInt
          val valid = dut.io.Sum_Vld.toBoolean
          val input = if (elapsed == 0) "Clear_Acc"
            else Mode5TestCases.lift(elapsed - 1).map(a => s"#$elapsed A=$a").getOrElse("Idle / hold")
          val goldenConsistent = expectedSum == partialSum &&
            (!expectedValid || expectedLoop == INT8Golden.mean16(expectedSum))

          check(table.get,
            Seq(clk, input, s"$sum / $loop / ${if (valid) 1 else 0}",
              s"$expectedSum / $expectedLoop / ${if (expectedValid) 1 else 0}"),
            sum == expectedSum && loop == expectedLoop && valid == expectedValid && goldenConsistent,
            Seq("Cycle / inputs processed" -> s"$clk / $processed",
              "Chain_Acc_Out" -> s"expected=$expectedSum, observed=$sum",
              "Loop_Acc_Out" -> s"expected=$expectedLoop, observed=$loop",
              "Sum_Vld" -> s"expected=$expectedValid, observed=$valid",
              "Software partial sum" -> partialSum))
        }
      }
      showGroup(baselineTable, Seq(baselineMode), baselineStart)

      val detailTable = new TU.ResultTable(Seq("Cycle" -> 5, "[Case]" -> 31,
        "[Signal]" -> 19, "[DUT]" -> 25, "[Golden]" -> 25), useColor = true)
      var commonCycle = SimCycle

      def drive(mode: Int, a: Int = 0, b: Int = 0, base: Int = 0, index: Int = 0,
                chainMax: Int = 0, chainIndex: Int = 0,
                clear: Boolean = false, count: Boolean = false): Unit = {
        dut.clockDomain.waitFallingEdge()
        dut.io.A #= a
        dut.io.B #= b
        dut.io.C #= (if (mode == 6) base else 0)
        dut.io.A_Idx #= index
        dut.io.Chain_Acc_In #= (if (mode == 6) 0 else base)
        dut.io.Chain_Max_Pld_In #= chainMax
        dut.io.Chain_Max_Idx_In #= chainIndex
        dut.io.Clear_Acc #= clear
        dut.io.Clear_Max #= clear
        dut.io.CntEnb #= count
        dut.io.Sel_Accu_Mux_C #= (mode == 6)
        dut.io.Sel_Accu_Mux_Acc #= (mode == 2 || mode == 4)
        dut.io.Sel_Cmpr_Mux_A #= (mode == 1 || mode == 2)
        dut.io.Sel_Cmpr_Mux_Loop #= (mode == 1 || mode == 3)
        dut.io.Sel_Chain_Mux_Max #= (mode == 2)
      }

      def edge(): Unit = {
        dut.clockDomain.waitRisingEdge()
        sleep(1)
        commonCycle += 1
      }

      def commonCheck(label: String, signal: String, observed: Any, expected: Any,
                      correct: Boolean): Unit =
        check(detailTable, Seq(commonCycle, label, signal, observed, expected), correct,
          Seq("Cycle / case" -> s"$commonCycle / $label", "Signal" -> signal,
            "Expected" -> expected, "Observed" -> observed,
            "Chain / Loop Acc" -> s"${dut.io.Chain_Acc_Out.toBigInt} / ${dut.io.Loop_Acc_Out.toBigInt}",
            "Loop Max" -> pair(dut.io.Loop_Max_Pld_Out.toInt, dut.io.Loop_Max_Idx_Out.toInt),
            "Chain Max" -> pair(dut.io.Chain_Max_Pld_Out.toInt, dut.io.Chain_Max_Idx_Out.toInt),
            "Sum_Vld" -> dut.io.Sum_Vld.toBoolean))

      def clearState(mode: Int, label: String): Unit = {
        drive(mode, clear = true)
        edge()
        val observed = s"${dut.io.Chain_Acc_Out.toBigInt} / ${dut.io.Loop_Acc_Out.toBigInt} / ${pair(dut.io.Loop_Max_Pld_Out.toInt, dut.io.Loop_Max_Idx_Out.toInt)} / ${dut.io.Sum_Vld.toBoolean}"
        commonCheck(label, "Clear Acc/Max/Vld", observed, "0 / 0 / 0@0 / false",
          dut.io.Chain_Acc_Out.toBigInt == 0 && dut.io.Loop_Acc_Out.toBigInt == 0 &&
            dut.io.Loop_Max_Pld_Out.toInt == 0 && dut.io.Loop_Max_Idx_Out.toInt == 0 && !dut.io.Sum_Vld.toBoolean)
      }

      TU.phase("Mode 1 - Vertical Sum: Common Input Sequences")
      println("    Check : Every prefix sum and running maximum/index; each row shows the final result of 8 inputs.")
      val sequenceTable = TU.table(Seq("[Sequence]" -> 12, "[Input]" -> 29,
        "[DUT] Acc / Max@index" -> 22, "[Golden] Acc / Max@index" -> 23, "[Matched]" -> 9))
      CommonSequences.foreach { sequence =>
        val start = report.result()
        clearState(1, s"${sequence.name}: clear")
        var sum = BigInt(0)
        var maxValue = 0
        var maxIndex = 0
        sequence.values.zipWithIndex.foreach { case (a, index) =>
          drive(1, a = a, b = 1, index = index)
          edge()
          sum = INT8Golden.mac(a, 1, sum)
          if (a >= maxValue) { maxValue = a; maxIndex = index }
          val observed = s"${dut.io.Loop_Acc_Out.toBigInt} / ${pair(dut.io.Loop_Max_Pld_Out.toInt, dut.io.Loop_Max_Idx_Out.toInt)}"
          val golden = s"$sum / ${pair(maxValue, maxIndex)}"
          commonCheck(s"${sequence.name}: input $index", "Acc / Max@index", observed, golden,
            observed == golden && dut.io.Chain_Acc_Out.toBigInt == sum && !dut.io.Sum_Vld.toBoolean)
        }
        val observed = s"${dut.io.Loop_Acc_Out.toBigInt} / ${pair(dut.io.Loop_Max_Pld_Out.toInt, dut.io.Loop_Max_Idx_Out.toInt)}"
        showGroup(sequenceTable, Seq(sequence.name, vector(sequence.values), observed,
          s"$sum / ${pair(maxValue, maxIndex)}"), start)
      }

      TU.phase("Mode 2 - Slash Sum: Common Input Sequences")
      println(s"    Check : The same four streams; chain sums rotate ${vector(CommonBases)}, chain scores rotate ${vector(CommonOperands)}.")
      val slashTable = TU.table(Seq("[Sequence]" -> 12, "[Final Input] A / Base / Max" -> 30,
        "[DUT] Acc / Max@index" -> 22, "[Golden] Acc / Max@index" -> 23, "[Matched]" -> 9))
      CommonSequences.zipWithIndex.foreach { case (sequence, sequenceIndex) =>
        val start = report.result()
        var finalInput = ""
        var observed = ""
        var golden = ""
        sequence.values.zipWithIndex.foreach { case (a, index) =>
          val base = CommonBases(index % CommonBases.length)
          val chainMax = CommonOperands((index + sequenceIndex) % CommonOperands.length)
          val chainIndex = 16 + index
          drive(2, a = a, b = 1, base = base, index = index, chainMax = chainMax, chainIndex = chainIndex)
          edge()
          val sum = INT8Golden.mac(a, 1, BigInt(base))
          val (maxValue, maxIndex) = if (a >= chainMax) (a, index) else (chainMax, chainIndex)
          finalInput = s"$a / $base / ${pair(chainMax, chainIndex)}"
          observed = s"${dut.io.Chain_Acc_Out.toBigInt} / ${pair(dut.io.Loop_Max_Pld_Out.toInt, dut.io.Loop_Max_Idx_Out.toInt)}"
          golden = s"$sum / ${pair(maxValue, maxIndex)}"
          commonCheck(s"${sequence.name}: input $index", "Acc / Max@index", observed, golden,
            observed == golden && dut.io.Loop_Acc_Out.toBigInt == sum && !dut.io.Sum_Vld.toBoolean &&
              dut.io.Chain_Max_Pld_Out.toInt == maxValue && dut.io.Chain_Max_Idx_Out.toInt == maxIndex)
        }
        showGroup(slashTable, Seq(sequence.name, finalInput, observed, golden), start)
      }

      TU.phase("Mode 3 - Top-K PE: Common Candidate Streams")
      println("    Check : Every pre-edge forwarded value/index and post-edge retained value/index; display the last candidate.")
      val topKTable = TU.table(Seq("[Sequence]" -> 12, "[Candidates]" -> 29,
        "[DUT] Forward / Kept" -> 23, "[Golden] Forward / Kept" -> 23, "[Matched]" -> 9))
      CommonSequences.foreach { sequence =>
        val start = report.result()
        clearState(3, s"${sequence.name}: clear")
        var keptValue = 0
        var keptIndex = 0
        var observed = ""
        var golden = ""
        sequence.values.zipWithIndex.foreach { case (value, index) =>
          drive(3, chainMax = value, chainIndex = index)
          sleep(1)
          val incomingWins = value >= keptValue
          val forwarded = if (incomingWins) pair(keptValue, keptIndex) else pair(value, index)
          val actualForward = pair(dut.io.Chain_Max_Pld_Out.toInt, dut.io.Chain_Max_Idx_Out.toInt)
          commonCheck(s"${sequence.name}: input $index before", "Forward value@index",
            actualForward, forwarded, actualForward == forwarded)
          edge()
          if (incomingWins) { keptValue = value; keptIndex = index }
          val kept = pair(keptValue, keptIndex)
          val actualKept = pair(dut.io.Loop_Max_Pld_Out.toInt, dut.io.Loop_Max_Idx_Out.toInt)
          commonCheck(s"${sequence.name}: input $index after", "Kept value@index",
            actualKept, kept, actualKept == kept)
          observed = s"$actualForward / $actualKept"
          golden = s"$forwarded / $kept"
        }
        showGroup(topKTable, Seq(sequence.name, vector(sequence.values), observed, golden), start)
      }

      def runMacGrid(mode: Int, title: String): Unit = {
        TU.phase(s"Mode $mode - $title: Common Input Grid")
        println(s"    Input : A/B=${vector(CommonOperands)}; Base=${vector(CommonBases)}; 7 x 7 x 3 = 147 combinations.")
        println(s"    Check : All combinations; each row shows B=${CommonOperands.last}, Base=${CommonBases.last} as an actual DUT/Golden example.")
        val gridTable = TU.table(Seq("[A]" -> 5, "[B x Base]" -> 11, "[Example] A * B + Base" -> 27,
          "[DUT] Acc" -> 12, "[Golden] Acc" -> 13, "[Matched]" -> 9))
        CommonOperands.foreach { a =>
          val start = report.result()
          var observed = BigInt(0)
          var golden = BigInt(0)
          for (b <- CommonOperands; base <- CommonBases) {
            drive(mode, a = a, b = b, base = base)
            edge()
            observed = dut.io.Chain_Acc_Out.toBigInt
            golden = INT8Golden.mac(a, b, BigInt(base))
            commonCheck(s"$title: $a * $b + $base", "Acc", observed, golden,
              observed == golden && dut.io.Loop_Acc_Out.toBigInt == golden && !dut.io.Sum_Vld.toBoolean)
          }
          showGroup(gridTable, Seq(a, "7 x 3", s"$a * ${CommonOperands.last} + ${CommonBases.last}", observed, golden), start)
        }
      }

      runMacGrid(4, "Q-K MAC")

      TU.phase("Mode 5 - Block Mean: Common Input Blocks")
      println("    Check : Four consecutive 16-input blocks, every partial sum and valid bit; each row shows block completion.")
      val meanTable = TU.table(Seq("[Block]" -> 12, "[Input]" -> 29,
        "[DUT] Sum / Loop / Vld" -> 23, "[Golden] Sum / Loop / Vld" -> 25, "[Matched]" -> 9))
      val clearStart = report.result()
      clearState(5, "Block Mean: clear")
      val cleared = s"${dut.io.Chain_Acc_Out.toBigInt} / ${dut.io.Loop_Acc_Out.toBigInt} / ${if (dut.io.Sum_Vld.toBoolean) 1 else 0}"
      showGroup(meanTable, Seq("Clear", "Clear_Acc", cleared, "0 / 0 / 0"), clearStart)
      var lastSum = BigInt(0)
      MeanSequences.foreach { sequence =>
        val start = report.result()
        var sum = BigInt(0)
        var observed = ""
        var golden = ""
        sequence.values.zipWithIndex.foreach { case (a, index) =>
          drive(5, a = a, b = 1, count = true)
          edge()
          sum = INT8Golden.mac(a, 1, sum)
          val valid = index == 15
          val loop = if (valid) INT8Golden.mean16(sum) else sum
          observed = s"${dut.io.Chain_Acc_Out.toBigInt} / ${dut.io.Loop_Acc_Out.toBigInt} / ${if (dut.io.Sum_Vld.toBoolean) 1 else 0}"
          golden = s"$sum / $loop / ${if (valid) 1 else 0}"
          commonCheck(s"${sequence.name}: input $index", "Sum / Loop / Vld", observed, golden, observed == golden)
        }
        val input = if (sequence.name == "Positive") "1..16"
          else if (sequence.name == "Negative") "-1..-16"
          else s"${vector(sequence.values.take(8))} x2"
        showGroup(meanTable, Seq(sequence.name, input, observed, golden), start)
        lastSum = sum
      }
      val idleStart = report.result()
      var held = ""
      for (index <- 0 until 2) {
        drive(5)
        edge()
        held = s"${dut.io.Chain_Acc_Out.toBigInt} / ${dut.io.Loop_Acc_Out.toBigInt} / ${if (dut.io.Sum_Vld.toBoolean) 1 else 0}"
        val golden = s"$lastSum / $lastSum / 0"
        commonCheck(s"Block Mean: idle $index", "Sum / Loop / Vld", held, golden, held == golden)
      }
      showGroup(meanTable, Seq("Idle / hold", "2 zero-input cycles", held, s"$lastSum / $lastSum / 0"), idleStart)

      runMacGrid(6, "Polynomial MAC")

      sleep(50)
    }
  }
}
