package SILENUS.Testing.TestCase

import spinal.core.sim._
import SILENUS.Config
import SILENUS.MSA.MSA_SA_INT8
import SILENUS.Testing.GoldenModels.INT8Golden
import scala.language.reflectiveCalls


object Test_MSA_SA_INT8 {

  private val RowCount = 4
  private val BlockCount = 4
  private val SplitBlock = 2

  // Original MSA_SA_INT8_Sim vectors: one Q/PSum lane per block.
  private val Bank0Q = Vector(
    Vector(  1,   2,   3,    4),
    Vector(  5,  -6,   7,   -8),
    Vector( -9,  10, -11,   12),
    Vector( 13, -14,  15, -128)
  )
  private val Bank1Q = Vector(
    Vector( -1,  -2,  -3,  -4),
    Vector( -5,   6,  -7,   8),
    Vector(  9, -10,  11, -12),
    Vector(-13,  14, -15, 127)
  )
  private val NextBank0Q = Vector(
    Vector(  16, -16,  32,  -32),
    Vector(  64, -64, 126, -127),
    Vector(-128, 127,   7,   -7),
    Vector(   3,  -3,   5,   -5)
  )
  private val NormalK0 = Vector(1, -2, 3, -4)
  private val NormalPSum = Vector(0, 10, -10, 100)
  private val SplitK0 = Vector(2, -3, 4, -5)
  private val SplitK1 = Vector(-2, 3, -4, 5)
  private val SplitPSum = Vector(0, 1, -2, 3)
  private val NextBank0K0 = Vector(-128, 127, -7, 5)
  private val NextBank0PSum = Vector(9, -16, 118, 9)

  // Distinct PE1 values in the two-PE configuration. PE0 keeps the originals.
  private val ExtraBank0Q = Vector(
    Vector( -7,   8,  -9,  10),
    Vector( 11, -12,  13, -14),
    Vector( 15, -16,  17, -18),
    Vector(-19,  20, -21,  22)
  )
  private val ExtraBank1Q = Vector(
    Vector(  4,  -3,   2,  -1),
    Vector( -8,   7,  -6,   5),
    Vector( 12, -11,  10,  -9),
    Vector(-16,  15, -14,  13)
  )
  private val ExtraNextBank0Q = Vector(
    Vector( 0,   1, -1,   2),
    Vector( 3,  -4,  5,  -6),
    Vector( 7,  -8,  9, -10),
    Vector(11, -12, 13, -14)
  )
  private val ExtraNormalPSum = Vector(1, -2, 3, -4)
  private val ExtraSplitPSum = Vector(5, -6, 7, -8)
  private val ExtraNextBank0PSum = Vector(17, -18, 19, -20)

  // Four rows with two values per QBlock. The one-PE configuration uses PE0.
  private val CommonBank0Q = Vector(
    Vector( 1, -2,  3, -4,  5, -6,  7, -8),
    Vector(-2,  3, -4,  5, -6,  7, -8,  1),
    Vector( 3, -4,  5, -6,  7, -8,  1, -2),
    Vector(-4,  5, -6,  7, -8,  1, -2,  3)
  )
  private val CommonBank1Q = Vector(
    Vector( 2,  1, -3,  4, -5,  6, -7,  8),
    Vector( 4, -3,  2, -1,  8, -7,  6, -5),
    Vector(-1,  2, -4,  3, -6,  5, -8,  7),
    Vector( 3, -4,  1, -2,  7, -8,  5, -6)
  )
  private val CommonNextBank0Q = Vector(
    Vector( 3, -1,  4, -2,  5, -3,  6, -4),
    Vector(-4,  2, -5,  3, -6,  4, -7,  5),
    Vector( 5, -3,  6, -4,  7, -5,  8, -6),
    Vector(-6,  4, -7,  5, -8,  6, -1,  7)
  )
  private val CommonK0 = Vector(
    Vector(-4,  1,  2, -1), Vector(-2,  3, -1,  2),
    Vector(-1, -2,  4,  1), Vector( 0,  1, -2,  3),
    Vector( 1,  2, -3,  4), Vector( 2, -1,  3, -2),
    Vector( 3,  4, -2,  1), Vector( 4, -3,  1,  2)
  )
  private val CommonK1 = Vector(
    Vector( 3, -2,  1,  2), Vector( 1,  4, -3, -1),
    Vector( 2, -1, -2,  3), Vector(-3,  2,  1,  4),
    Vector( 4,  1, -1, -2), Vector(-1,  3,  2, -4),
    Vector( 2, -4,  3,  1), Vector(-2,  1,  4, -3)
  )
  private val CommonPSumBases = Vector(-16, -8, -4, 0, 4, 8, 12, 16)
  private case class CommonWork(name: String, bankSel: Boolean, q: Vector[Vector[Int]],
                                split: Boolean, loadNext: Option[Vector[Vector[Int]]])
  private case class CommonSample(cycle: Int, values: Vector[BigInt])
  private case class BatchSummary(name: String, matchedDots: Int, checkedCycles: Int,
                                  failedCycles: Int, peakDueLanes: Int)

  private case class Work(
                           name: String, start: Int, q: Vector[Vector[Int]],
                           k0: Vector[Int], k1: Option[Vector[Int]], psum: Vector[Int],
                         )
  private case class QLoad(bank: String, row: Int, values: Vector[Int])
  private case class Output(lane: Int, value: BigInt, equation: String)

  private def lanes(primary: Vector[Int], extra: Vector[Int], peCount: Int): Vector[Int] =
    Vector.tabulate(BlockCount * peCount) { lane =>
      val block = lane / peCount
      if (lane % peCount == 0) primary(block) else extra(block)
    }

  private def qLanes(primary: Vector[Vector[Int]], extra: Vector[Vector[Int]], peCount: Int): Vector[Vector[Int]] =
    Vector.tabulate(RowCount)(row => lanes(primary(row), extra(row), peCount))

  private def commonQLanes(values: Vector[Vector[Int]], peCount: Int): Vector[Vector[Int]] =
    values.map(row => Vector.tabulate(BlockCount * peCount)(lane => row((lane / peCount) * 2 + lane % peCount)))

  private def vector(values: Seq[Any]): String = values.mkString("[", ",", "]")

  def main(args: Array[String]): Unit = runAll().requireSuccess()

  def runAll(): TestResult = TU.runModule("MSA_SA_INT8") { report =>
    TU.header("MSA SA INT8: Common Streaming Dot Products", Seq(
      "Configurations" -> "4 rows x 4 QBlocks x 1 PE, followed by 4 rows x 4 QBlocks x 2 PEs.",
      "Equation" -> "Output(input,lane) = sum_over_rows(Q(row,lane) * K(input,row)) + PSum(input,lane).",
      "Data Format" -> "Signed INT8 Q/K and INT32 accumulation; common Q in [-8,8], K in [-4,4].",
      "Common Inputs" -> "Eight consecutive K vectors in normal Bank0, split Bank1 and reloaded Bank0 batches.",
      "K0 Vectors" -> CommonK0.map(vector).mkString(" "),
      "K1 Vectors" -> CommonK1.map(vector).mkString(" "),
      "PSum Base" -> s"${vector(CommonPSumBases)}; initial PSum(input,lane) = base(input) + lane - 3.",
      "Timing" -> "Input g exits lane j at batch step g + 3 + j; all lanes checked every cycle.",
      "Q Buffer" -> "Load Bank1 during Bank0 computation, then reload Bank0 during Bank1 computation.",
      "Display" -> "First, fully overlapped and last output cycles; every input is included in batch summaries.",
      "Coverage" -> "72 baseline records plus 48 common vector inputs producing 288 complete dot products."
    ))
    runConfiguration(peCount = 1, report = report)
    runConfiguration(peCount = 2, report = report)
  }

  private def runConfiguration(peCount: Int, report: TestReport): Unit = {
    require(peCount == 1 || peCount == 2)
    val LaneCount = BlockCount * peCount
    val bank0 = qLanes(Bank0Q, ExtraBank0Q, peCount)
    val bank1 = qLanes(Bank1Q, ExtraBank1Q, peCount)
    val nextBank0 = qLanes(NextBank0Q, ExtraNextBank0Q, peCount)

    val PrepareBank0Clk = 3
    val PreloadBank0Start = PrepareBank0Clk + 1
    val ActivateBank0Clk = PreloadBank0Start + RowCount
    val NormalStart = ActivateBank0Clk + 1
    val PhaseCycles = RowCount + LaneCount - 1
    val ActivateBank1Clk = NormalStart + PhaseCycles
    val SplitStart = ActivateBank1Clk + 1

    // For row r, K0 reaches lane j at start+r+j. The bypass reaches block b
    // after b cycles, so K1 launches at start+r+b*(peCount-1). The top select
    // pulse at start+b*peCount is delayed by r rows to meet that K1 operand.
    val SplitSelectTopClk = SplitStart + SplitBlock * peCount
    val ActivateNextBank0Clk = SplitStart + PhaseCycles
    val NextBank0Start = ActivateNextBank0Clk + 1
    val NextBank0OutputStart = NextBank0Start + RowCount - 1
    val LastOutputClk = NextBank0OutputStart + LaneCount - 1
    val SimCycle = LastOutputClk + 2

    val phases = Vector(
      Work("Bank0 normal", NormalStart, bank0, NormalK0, None, lanes(NormalPSum, ExtraNormalPSum, peCount)),
      Work("Bank1 split", SplitStart, bank1, SplitK0, Some(SplitK1), lanes(SplitPSum, ExtraSplitPSum, peCount)),
      Work("Bank0 new", NextBank0Start, nextBank0, NextBank0K0, None,
        lanes(NextBank0PSum, ExtraNextBank0PSum, peCount))
    )

    // Separate workspaces preserve both configurations' RTL and waveforms.
    Config.sim.workspaceName(s"MSA_SA_INT8_PE$peCount").compile {
      MSA_SA_INT8(RowCount = RowCount, BlockCount = BlockCount, PECount = peCount)
    }.doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      val baselineDetail = new TU.ResultTable(Seq("Cycle" -> 5, "Output" -> 8, "[Equation]" -> 58,
        "[DUT]" -> 12, "[Golden]" -> 12), useColor = true)

      def check(t: TU.ResultTable, cells: => Seq[Any], correct: Boolean,
                details: => Seq[(String, Any)]): Unit = {
        if (!correct) t.header()
        report.check(t, cells, correct, details, showSuccess = false)
      }

      def showGroup(t: TU.ResultTable, cells: Seq[Any], start: TestResult): Unit = {
        val end = report.result()
        val checked = end.checked - start.checked
        val failed = end.failed - start.failed
        require(checked > 0, "An input group must execute checks")
        t.row(cells :+ s"${checked - failed}/$checked", failed == 0)
      }

      TU.phase(s"PECount=$peCount - Original Functional Checks")
      val baselineTable = TU.table(Seq("[Configuration]" -> 28, "[Matched]" -> 11))
      val baselineStart = report.result()

      for (clk <- 0 until SimCycle) {
        val bankSel = (clk >= PrepareBank0Clk && clk < ActivateBank0Clk) ||
          (clk >= ActivateBank1Clk && clk < ActivateNextBank0Clk)
        val qLoad =
          if (clk >= PreloadBank0Start && clk < ActivateBank0Clk) {
            val row = RowCount - 1 - (clk - PreloadBank0Start)
            Some(QLoad("Bank0", row, bank0(row)))
          } else if (clk >= NormalStart && clk < NormalStart + RowCount) {
            val row = RowCount - 1 - (clk - NormalStart)
            Some(QLoad("Bank1", row, bank1(row)))
          } else if (clk >= SplitStart && clk < SplitStart + RowCount) {
            val row = RowCount - 1 - (clk - SplitStart)
            Some(QLoad("Bank0 new", row, nextBank0(row)))
          } else None

        dut.io.QBankSel #= bankSel
        dut.io.QLoadEn #= qLoad.nonEmpty
        dut.io.KSelectTop #= (if (clk == SplitSelectTopClk) 1 << SplitBlock else 0)
        for (row <- 0 until RowCount) {
          dut.io.K0_In(row) #= 0
          dut.io.K1_In(row) #= 0
        }
        for (lane <- 0 until LaneCount) {
          dut.io.QLoad_In(lane / peCount)(lane % peCount) #= 0
          dut.io.PSum_In(lane / peCount)(lane % peCount) #= 0
        }

        qLoad.foreach { load =>
          for (lane <- 0 until LaneCount) {
            dut.io.QLoad_In(lane / peCount)(lane % peCount) #= load.values(lane)
          }
        }

        phases.foreach { phase =>
          // K0 and K1 may launch into different rows on the same cycle.
          for (row <- 0 until RowCount) {
            if (clk == phase.start + row) {
              dut.io.K0_In(row) #= phase.k0(row)
            }
            phase.k1.foreach { k1 =>
              if (clk == phase.start + SplitBlock * (peCount - 1) + row) {
                dut.io.K1_In(row) #= k1(row)
              }
            }
          }
          val lane = clk - phase.start
          if (lane >= 0 && lane < LaneCount) {
            dut.io.PSum_In(lane / peCount)(lane % peCount) #= phase.psum(lane)
          }
        }

        // Golden values are full mathematical dot products; timing follows the
        // external launch schedule rather than internal DUT register contents.
        val output = phases.find(phase => clk >= phase.start + RowCount - 1 &&
          clk < phase.start + RowCount - 1 + LaneCount).map { phase =>
          val lane = clk - phase.start - RowCount + 1
          val k = phase.k1.filter(_ => lane / peCount >= SplitBlock).getOrElse(phase.k0)
          val q = phase.q.map(_(lane))
          val value = INT8Golden.dot(q, k, BigInt(phase.psum(lane)))
          val equation = q.zip(k).map { case (a, b) => s"$a*$b" }.mkString(" + ") + s" + ${phase.psum(lane)}"
          Output(lane, value, equation)
        }

        dut.clockDomain.waitRisingEdge()
        sleep(1)

        if (clk >= PrepareBank0Clk) {
          val expected = Vector.tabulate(LaneCount)(lane => output.filter(_.lane == lane).map(_.value).getOrElse(BigInt(0)))
          val observed = Vector.tabulate(LaneCount)(lane => dut.io.PSum_Out(lane / peCount)(lane % peCount).toBigInt)
          val location = output.map(o => s"B${o.lane / peCount}/PE${o.lane % peCount}").getOrElse("-")
          val shown = output.map(o => observed(o.lane).toString)
            .getOrElse(if (observed.forall(_ == 0)) "all 0" else vector(observed))
          val golden = output.map(_.value.toString).getOrElse("all 0")
          check(baselineDetail, Seq(clk, location, output.map(_.equation).getOrElse("No dot product due"), shown, golden),
            observed == expected,
            Seq("Configuration" -> s"$RowCount rows x $BlockCount blocks x $peCount PEs",
              "Q Loading" -> qLoad.map(load => s"${load.bank} / Row${load.row}").getOrElse("None"),
              "Cycle / output" -> s"$clk / $location",
              "PSum_Out (all lanes)" -> s"expected=${vector(expected)}, observed=${vector(observed)}"))
        }
      }
      showGroup(baselineTable, Seq(s"4 rows x 4 blocks x $peCount PE(s)"), baselineStart)

      var commonCycle = SimCycle
      val zeroK = Vector.fill(RowCount)(0)
      val zeroLanes = Vector.fill(LaneCount)(0)
      val zeroOutput = Vector.fill(LaneCount)(BigInt(0))
      val commonDetail = new TU.ResultTable(Seq("Cycle" -> 5, "[Batch]" -> 17, "[Step]" -> 6,
        "[DUT] PSum" -> 34, "[Golden] PSum" -> 34), useColor = true)

      def tick(bankSel: Boolean, qLoad: Option[Vector[Int]] = None,
               k0: Vector[Int] = zeroK, k1: Vector[Int] = zeroK,
               select: Int = 0, psum: Vector[Int] = zeroLanes): CommonSample = {
        require(k0.length == RowCount && k1.length == RowCount && psum.length == LaneCount)
        require(qLoad.forall(_.length == LaneCount))
        dut.clockDomain.waitFallingEdge()
        dut.io.QBankSel #= bankSel
        dut.io.QLoadEn #= qLoad.nonEmpty
        dut.io.KSelectTop #= select
        for (row <- 0 until RowCount) {
          dut.io.K0_In(row) #= k0(row)
          dut.io.K1_In(row) #= k1(row)
        }
        for (lane <- 0 until LaneCount) {
          dut.io.QLoad_In(lane / peCount)(lane % peCount) #= qLoad.fold(0)(_(lane))
          dut.io.PSum_In(lane / peCount)(lane % peCount) #= psum(lane)
        }
        dut.clockDomain.waitRisingEdge()
        sleep(1)
        val observed = Vector.tabulate(LaneCount)(lane => dut.io.PSum_Out(lane / peCount)(lane % peCount).toBigInt)
        val sample = CommonSample(commonCycle, observed)
        commonCycle += 1
        sample
      }

      val commonBank0 = commonQLanes(CommonBank0Q, peCount)
      val commonBank1 = commonQLanes(CommonBank1Q, peCount)
      val commonNextBank0 = commonQLanes(CommonNextBank0Q, peCount)

      TU.phase(s"PECount=$peCount - Common Bank0 Preload")
      val preloadTable = TU.table(Seq("[Q Rows Loaded]" -> 16, "[DUT] PSum" -> 28,
        "[Golden] PSum" -> 28, "[Matched]" -> 11))
      val preloadStart = report.result()
      var preloadOutput = zeroOutput
      for (step <- 0 until RowCount) {
        val row = RowCount - 1 - step
        val sample = tick(bankSel = true, qLoad = Some(commonBank0(row)))
        preloadOutput = sample.values
        check(commonDetail, Seq(sample.cycle, "Bank0 preload", step, vector(sample.values), vector(zeroOutput)),
          sample.values == zeroOutput,
          Seq("Configuration" -> s"PECount=$peCount", "Q row supplied" -> row,
            "PSum_Out" -> s"expected=${vector(zeroOutput)}, observed=${vector(sample.values)}"))
      }
      showGroup(preloadTable, Seq(RowCount, vector(preloadOutput), vector(zeroOutput)), preloadStart)

      val commonPhases = Vector(
        CommonWork("Bank0 normal", false, commonBank0, split = false, loadNext = Some(commonBank1)),
        CommonWork("Bank1 split", true, commonBank1, split = true, loadNext = Some(commonNextBank0)),
        CommonWork("Bank0 reloaded", false, commonNextBank0, split = false, loadNext = None)
      )
      val batchSummaries = Vector.newBuilder[BatchSummary]

      commonPhases.foreach { phase =>
        TU.phase(s"PECount=$peCount - Common ${phase.name}")
        println(s"    Input : Eight consecutive K vectors; ${if (phase.split) s"K1 takes over at QB$SplitBlock" else "all columns use K0"}.")
        println(s"    Check : First, fully overlapped and last output cycles shown; all $LaneCount lanes checked every cycle.")
        phase.loadNext.foreach(_ => println("    Q Load: Fill the next Q bank during the first four compute cycles."))
        val start = report.result()
        val goldenByInput = Vector.tabulate(CommonK0.length) { input =>
          Vector.tabulate(LaneCount) { lane =>
            val k = if (phase.split && lane / peCount >= SplitBlock) CommonK1(input) else CommonK0(input)
            val q = phase.q.map(_(lane))
            INT8Golden.dot(q, k, BigInt(CommonPSumBases(input) + lane - 3))
          }
        }
        val observedByInput = Array.fill(CommonK0.length, LaneCount)(BigInt(0))
        val captured = Array.fill(CommonK0.length, LaneCount)(false)
        val previews = Vector.newBuilder[(Seq[Any], Boolean)]
        val shownSteps = Set(RowCount - 1, RowCount + LaneCount - 2,
          RowCount + CommonK0.length + LaneCount - 3)
        val bypassOffset = if (phase.split) SplitBlock * (peCount - 1) else 0
        var peakDueLanes = 0

        // The last cycle is an all-zero drain before switching the compute bank.
        for (step <- 0 until RowCount + CommonK0.length + LaneCount - 1) {
          val k0 = Vector.tabulate(RowCount)(row => CommonK0.lift(step - row).fold(0)(_(row)))
          val k1 = Vector.tabulate(RowCount)(row => CommonK1.lift(step - row - bypassOffset).fold(0)(_(row)))
          val psum = Vector.tabulate(LaneCount)(lane =>
            CommonPSumBases.lift(step - lane).map(base => base + lane - 3).getOrElse(0))
          val qLoad = phase.loadNext.filter(_ => step < RowCount).map(_(RowCount - 1 - step))
          val selectInput = step - SplitBlock * peCount
          val select = if (phase.split && selectInput >= 0 && selectInput < CommonK0.length) 1 << SplitBlock else 0
          val sample = tick(phase.bankSel, qLoad, k0, k1, select, psum)

          val due = Vector.tabulate(LaneCount) { lane =>
            val input = step - RowCount + 1 - lane
            if (input >= 0 && input < CommonK0.length) Some(input) else None
          }
          val expected = Vector.tabulate(LaneCount)(lane => due(lane).map(input => goldenByInput(input)(lane)).getOrElse(BigInt(0)))
          val dueInputs = due.map(_.fold("-")(_.toString))
          val dueCount = due.count(_.nonEmpty)
          peakDueLanes = math.max(peakDueLanes, dueCount)
          val mismatch = sample.values.zip(expected).indexWhere { case (actual, golden) => actual != golden }
          check(commonDetail, Seq(sample.cycle, phase.name, step, vector(sample.values), vector(expected)),
            sample.values == expected,
            Seq("Configuration" -> s"$RowCount rows x $BlockCount blocks x $peCount PEs",
              "Batch / cycle / step" -> s"${phase.name} / ${sample.cycle} / $step",
              "Due input per lane" -> vector(dueInputs),
              "Location" -> (if (mismatch >= 0) s"QB${mismatch / peCount}/PE${mismatch % peCount}" else "None"),
              "Input group" -> (if (mismatch >= 0) dueInputs(mismatch) else "None"),
              "PSum_Out" -> s"expected=${vector(expected)}, observed=${vector(sample.values)}"))

          for (lane <- 0 until LaneCount; input <- due(lane)) {
            observedByInput(input)(lane) = sample.values(lane)
            captured(input)(lane) = true
          }
          if (shownSteps.contains(step)) {
            previews += ((Seq(step, vector(dueInputs), vector(sample.values), vector(expected),
              s"$dueCount/$LaneCount"), sample.values == expected))
          }
        }

        require(captured.forall(_.forall(identity)), "Not every common input produced a dot product in every lane")
        require(peakDueLanes == LaneCount, "The common batch did not fill all output lanes")
        val previewTable = TU.table(Seq("[Step]" -> 6, "[Input # per Lane]" -> 21,
          "[DUT] PSum" -> 34, "[Golden] PSum" -> 34, "[Due Lanes]" -> 11))
        previews.result().foreach { case (cells, correct) => previewTable.row(cells, correct) }
        val matchedDots = goldenByInput.indices.map { input =>
          observedByInput(input).zip(goldenByInput(input)).count { case (actual, golden) => actual == golden }
        }.sum
        val end = report.result()
        batchSummaries += BatchSummary(phase.name, matchedDots, end.checked - start.checked,
          end.failed - start.failed, peakDueLanes)
      }

      TU.phase(s"PECount=$peCount - Common Batch Summary")
      val summaryTable = TU.table(Seq("[Batch]" -> 17, "[Inputs]" -> 9, "[Dot Matched]" -> 15,
        "[Cycle Matched]" -> 17, "[Peak Due Lanes]" -> 16))
      val dotsPerBatch = CommonK0.length * LaneCount
      batchSummaries.result().foreach { batch =>
        summaryTable.row(Seq(batch.name, CommonK0.length, s"${batch.matchedDots}/$dotsPerBatch",
          s"${batch.checkedCycles - batch.failedCycles}/${batch.checkedCycles}", s"${batch.peakDueLanes}/$LaneCount"),
          batch.matchedDots == dotsPerBatch && batch.checkedCycles > 0 && batch.failedCycles == 0)
      }

      sleep(50)
    }
  }
}
