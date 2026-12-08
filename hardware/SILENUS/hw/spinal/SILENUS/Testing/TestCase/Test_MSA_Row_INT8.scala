package SILENUS.Testing.TestCase

import spinal.core.sim._
import SILENUS.Config
import SILENUS.MSA.MSA_Row_INT8
import SILENUS.Testing.GoldenModels.INT8Golden
import scala.language.reflectiveCalls


object Test_MSA_Row_INT8 {

  private val BlockCount = 4
  private val PECount = 2
  private val TotalPECount = BlockCount * PECount
  private val SplitBlock = 2
  private val ZeroQ = Vector.fill(TotalPECount)(0)
  private val ZeroPSum = Vector.fill(TotalPECount)(BigInt(0))

  // Original MSA_Row_INT8_Sim data and timing.
  private val Bank0Q = Vector(1, 2, 3, 4, 5, 6, 7, -128)
  private val Bank1Q = Vector(-1, -2, -3, -4, -5, -6, -7, 127)
  private val NextBank0Q = Vector(9, -10, 11, -12, 64, -64, 126, -127)
  private val NormalK0 = 3
  private val SplitK0 = 2
  private val SplitK1 = -4
  private val NextBank0K0 = -128
  private val NormalPSum = Vector(0, 1, -1, 2, -2, 3, -3, 100)
  private val SplitPSum = Vector.fill(TotalPECount)(0)
  private val NextBank0PSum = Vector(0, 1, 2, 3, 8192, -8192, 16000, -16000)
  private val PreloadBank0Clk = 3
  private val NormalStart = PreloadBank0Clk + 1
  private val SplitStart = NormalStart + TotalPECount
  private val SplitK1Launch = SplitStart + SplitBlock * (PECount - 1)
  private val SplitK1Inject = SplitStart + SplitBlock * PECount
  private val SplitBypassOut = SplitK1Launch + BlockCount - 1
  private val NextBank0Start = SplitStart + TotalPECount
  private val SimCycle = NextBank0Start + TotalPECount + 3

  private case class PEInput(k: Int, psum: Int)
  private val PEBank0Q = 3
  private val PEBank1Q = -5
  private val PENextBank0Q = -128
  private val PEBank0Cases = Vector(
    PEInput(   4,       1), PEInput(  -5,       7), PEInput(   0,      -9),
    PEInput( 127,     100), PEInput(-128,    -100), PEInput(   2,      -6),
    PEInput(   1,       0), PEInput(  -1,       0), PEInput(  64,    -192),
    PEInput( -64,     192), PEInput( 126, 2000000), PEInput(-127,-2000000)
  )
  private val PEBank1Cases = Vector(
    PEInput(   3,       1), PEInput(  -4,      -2), PEInput( 127,       0),
    PEInput(-128,      10), PEInput(   0,     -20), PEInput(   6,      30),
    PEInput(   1,       0), PEInput(  -1,       0), PEInput(  64,     320),
    PEInput( -64,    -320), PEInput( 126, 2000000), PEInput(-127,-2000000)
  )
  private val PENextBank0Cases = Vector(
    PEInput(-128,       0), PEInput( 127,       0), PEInput(   1, 1000000),
    PEInput(  -1,-1000000), PEInput(   0,  123456), PEInput(   2,     256),
    PEInput(   1,       0), PEInput(  -1,       0), PEInput(  64,    8192),
    PEInput( -64,   -8192), PEInput( 126, 2000000), PEInput(-127,-2000000)
  )

  private case class QBlockInput(q: Int, psum: Int)
  private val QBlockBank0Cases = Vector(
    QBlockInput(1, 0), QBlockInput(-2, 1), QBlockInput(3, -9), QBlockInput(-128, 100)
  )
  private val QBlockBank1Cases = Vector(
    QBlockInput(-5, 1), QBlockInput(6, -2), QBlockInput(-7, 4), QBlockInput(127, 8)
  )
  private val QBlockNextBank0Cases = Vector(
    QBlockInput(9, 0), QBlockInput(-10, 1), QBlockInput(64, 8192), QBlockInput(-64, -8192)
  )
  private val QBlockBank0K = 3
  private val QBlockBank1K = -4
  private val QBlockNextBank0K = -128
  private val BypassTransitK = -11
  private val UnselectedK = 99

  private val CommonBank0Q = Vector(1, -2, 3, -4, 5, -6, 7, -8)
  private val CommonBank1Q = Vector(-3, 4, -1, 2, 0, 6, -5, 8)
  private case class CommonInput(k0: Int, k1: Int, psumBase: Int)
  private val CommonInputs = Vector(
    CommonInput(-8,  3, -16), CommonInput(-4,  6, -8),
    CommonInput(-2, -3,  -4), CommonInput(-1,  1,  0),
    CommonInput( 0, -6,   4), CommonInput( 2,  0,  8),
    CommonInput( 4,  5,  12), CommonInput( 8, -2, 16)
  )
  private case class CommonRoute(name: String, split: Option[Int])
  private val CommonRoutes = Vector(
    CommonRoute("K0 only", None),
    CommonRoute("K0/K1 split", Some(SplitBlock)),
    CommonRoute("K1 only", Some(0))
  )
  private val ShownCommonInputs = Vector(0, 3, 7)
  private case class BatchSummary(bank: String, route: String, matchedMacs: Int,
                                  checkedCycles: Int, failedCycles: Int)

  private case class Sample(
                             cycle: Int, qBefore: Vector[Int], qAfter: Vector[Int],
                             psum: Vector[BigInt], kChain: Int, kBypass: Int,
                           )
  private case class Expected(
                               psum: Vector[BigInt], qAfter: Vector[Int],
                               kChain: Int = 0, kBypass: Int = 0,
                               qBefore: Option[Vector[Int]] = None,
                             )
  private case class MacView(bank: String, lane: Int, source: String, q: Int, k: Int, psum: Int)

  private def vector(values: Seq[Any]): String = values.mkString("[", ",", "]")
  private def filled(q: Int): Vector[Int] = Vector.fill(TotalPECount)(q)
  private def repeatQ(cases: Vector[QBlockInput]): Vector[Int] =
    Vector.tabulate(TotalPECount)(lane => cases(lane % cases.length).q)

  def main(args: Array[String]): Unit = runAll().requireSuccess()

  def runAll(): TestResult = TU.runModule("MSA_Row_INT8") { report =>
    TU.header("MSA Row INT8: Double Buffering and Two K Streams", Seq(
      "Array" -> "4 QBlocks x 2 PEs = 8 parallel PSum lanes; signed INT8 / INT32.",
      "Equation" -> "PSum_Out(lane) = Q(lane) * arriving K(lane) + PSum_In(lane).",
      "Timing" -> "K chain: one cycle per PE; K bypass: one cycle per QBlock.",
      "Q Buffer" -> "Compute in one bank while loading the other; check Q before and after loading.",
      "Common Inputs" -> "Two Q banks x three routes x eight consecutive K/PSum inputs; 384 active MAC results.",
      "K0 Stream" -> vector(CommonInputs.map(_.k0)),
      "K1 Stream" -> vector(CommonInputs.map(_.k1)),
      "PSum Base" -> s"${vector(CommonInputs.map(_.psumBase))}; PSum(lane) = base + lane - 3.",
      "Display" -> "Baseline groups, three complete input examples per batch and a six-batch summary.",
      "Coverage" -> "All original Row/PE/QBlock checks plus common streaming data; failures always print details."
    ))

    Config.sim.compile { MSA_Row_INT8(BlockCount = BlockCount, PECount = PECount) }.doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      var cycle = 0
      val macTable = new TU.ResultTable(Seq("Cycle" -> 5, "Bank" -> 9, "Location" -> 8,
        "K Source" -> 10, "[Input] Q * K + PSum" -> 29,
        "[DUT] PSum" -> 12, "[Golden] PSum" -> 13), useColor = true)

      def check(t: TU.ResultTable, cells: => Seq[Any], correct: Boolean,
                details: => Seq[(String, Any)]): Unit = {
        if (!correct) t.header()
        report.check(t, cells, correct, details, showSuccess = false)
      }

      // Presentation rows summarize recorded checks without adding records.
      def showGroup(t: TU.ResultTable, cells: Seq[Any], start: TestResult): Unit = {
        val end = report.result()
        val checked = end.checked - start.checked
        val failed = end.failed - start.failed
        require(checked > 0, "An input group must execute checks")
        t.row(cells :+ s"${checked - failed}/$checked", failed == 0)
      }

      def tick(
                bankSel: Boolean = false, load: Boolean = false, q: Vector[Int] = ZeroQ,
                k0: Int = 0, k1: Int = 0, select: Int = 0, psum: Vector[Int] = ZeroQ,
              ): Sample = {
        require(q.length == TotalPECount && psum.length == TotalPECount)
        dut.io.QBankSel #= bankSel
        dut.io.QLoadEn #= load
        dut.io.K0_In #= k0
        dut.io.K1_In #= k1
        dut.io.KSelect #= select
        for (lane <- 0 until TotalPECount) {
          dut.io.QLoad_In(lane / PECount)(lane % PECount) #= q(lane)
          dut.io.PSum_In(lane / PECount)(lane % PECount) #= psum(lane)
        }
        sleep(1)
        val before = Vector.tabulate(TotalPECount)(lane =>
          dut.io.QLoad_Out(lane / PECount)(lane % PECount).toInt)
        dut.clockDomain.waitRisingEdge()
        sleep(1)
        val sample = Sample(cycle, before,
          Vector.tabulate(TotalPECount)(lane => dut.io.QLoad_Out(lane / PECount)(lane % PECount).toInt),
          Vector.tabulate(TotalPECount)(lane => dut.io.PSum_Out(lane / PECount)(lane % PECount).toBigInt),
          dut.io.KChain_Out.toInt, dut.io.KBypass_Out.toInt)
        cycle += 1
        sample
      }

      def loadTable(): TU.ResultTable =
        new TU.ResultTable(Seq("Cycle" -> 5, "Bank" -> 8, "[Event]" -> 25,
          "[DUT] Q0 pre/post" -> 23, "[Golden] Q0 pre/post" -> 23), useColor = true)

      def checkLoad(s: Sample, table: TU.ResultTable, bank: String, event: String,
                    before: Vector[Int], after: Vector[Int]): Unit = {
        check(table, Seq(s.cycle, bank, event, s"${s.qBefore.head} -> ${s.qAfter.head}",
          s"${before.head} -> ${after.head}"),
          s.qBefore == before && s.qAfter == after && s.psum == ZeroPSum && s.kChain == 0 && s.kBypass == 0,
          Seq("Cycle" -> s.cycle,
            "QLoad_Out before" -> s"expected=${vector(before)}, observed=${vector(s.qBefore)}",
            "QLoad_Out after" -> s"expected=${vector(after)}, observed=${vector(s.qAfter)}",
            "PSum_Out" -> s"expected=${vector(ZeroPSum)}, observed=${vector(s.psum)}",
            "KChain_Out / KBypass_Out" -> s"expected=0/0, observed=${s.kChain}/${s.kBypass}"))
      }

      def checkMac(s: Sample, expected: Expected, view: MacView): Unit = {
        val location = s"QB${view.lane / PECount}/PE${view.lane % PECount}"
        check(macTable, Seq(s.cycle, view.bank, location, s"${view.source}=${view.k}",
          s"${view.q} * ${view.k} + ${view.psum}", s.psum(view.lane), expected.psum(view.lane)),
          s.psum == expected.psum && s.qAfter == expected.qAfter &&
            expected.qBefore.forall(_ == s.qBefore) &&
            s.kChain == expected.kChain && s.kBypass == expected.kBypass,
          Seq("Cycle / displayed location" -> s"${s.cycle} / $location",
            "Bank / input group" -> view.bank,
            "PSum_Out (all lanes)" -> s"expected=${vector(expected.psum)}, observed=${vector(s.psum)}",
            "QLoad_Out after" -> s"expected=${vector(expected.qAfter)}, observed=${vector(s.qAfter)}",
            "QLoad_Out before" -> s"expected=${expected.qBefore.map(vector).getOrElse("not sampled for comparison")}, observed=${vector(s.qBefore)}",
            "KChain_Out" -> s"expected=${expected.kChain}, observed=${s.kChain}",
            "KBypass_Out" -> s"expected=${expected.kBypass}, observed=${s.kBypass}"))
      }

      TU.phase("Original Row, PE and QBlock Checks")
      val baselineTable = TU.table(Seq("[Scenario]" -> 34, "[Matched]" -> 11))
      var baselineStart = report.result()

      // 1. Preserve the original Row stimulus, phase boundaries and 25 checks.
      var preloadTable: Option[TU.ResultTable] = None
      for (clk <- 0 until SimCycle) {
        if (clk == PreloadBank0Clk) preloadTable = Some(loadTable())

        val view =
          if (clk >= NormalStart && clk < SplitStart) {
            val lane = clk - NormalStart
            Some(MacView("Bank0", lane, "K0", Bank0Q(lane), NormalK0, NormalPSum(lane)))
          } else if (clk >= SplitStart && clk < NextBank0Start) {
            val lane = clk - SplitStart
            val useK1 = lane / PECount >= SplitBlock
            Some(MacView("Bank1", lane, if (useK1) "K1" else "K0", Bank1Q(lane),
              if (useK1) SplitK1 else SplitK0, SplitPSum(lane)))
          } else if (clk >= NextBank0Start && clk < NextBank0Start + TotalPECount) {
            val lane = clk - NextBank0Start
            Some(MacView("Bank0 new", lane, "K0", NextBank0Q(lane), NextBank0K0, NextBank0PSum(lane)))
          } else None

        val psum = view.map(v => ZeroQ.updated(v.lane, v.psum)).getOrElse(ZeroQ)
        val qLoad = if (clk == PreloadBank0Clk) Bank0Q
          else if (clk == NormalStart) Bank1Q
          else if (clk == SplitStart) NextBank0Q else ZeroQ
        val s = tick(
          bankSel = clk == PreloadBank0Clk || (clk >= SplitStart && clk < NextBank0Start),
          load = clk == PreloadBank0Clk || clk == NormalStart || clk == SplitStart,
          q = qLoad,
          k0 = if (clk == NormalStart) NormalK0 else if (clk == SplitStart) SplitK0
            else if (clk == NextBank0Start) NextBank0K0 else 0,
          k1 = if (clk == SplitK1Launch) SplitK1 else 0,
          select = if (clk == SplitK1Inject) 1 << SplitBlock else 0, psum = psum)

        if (clk == PreloadBank0Clk) checkLoad(s, preloadTable.get, "Bank0", "Parallel preload", ZeroQ, Bank0Q)
        view.foreach { v =>
          val result = INT8Golden.mac(v.q, v.k, BigInt(v.psum))
          val forward = if (clk < SplitStart) Bank1Q else if (clk < NextBank0Start) NextBank0Q else Bank1Q
          val before = if (clk == NormalStart) Some(ZeroQ) else if (clk == SplitStart) Some(Bank0Q) else None
          checkMac(s, Expected(ZeroPSum.updated(v.lane, result), forward,
            kChain = if (v.lane == TotalPECount - 1) v.k else 0,
            kBypass = if (clk == SplitBypassOut) SplitK1 else 0, qBefore = before), v)
        }
      }
      showGroup(baselineTable, Seq("Original Row sequence"), baselineStart)
      baselineStart = report.result()

      // 2. Send every original PE input through every lane. Expected operands
      // follow the specified one-cycle-per-PE delay, independent of DUT state.
      val peLoadTable = loadTable()
      checkLoad(tick(bankSel = true, load = true, q = filled(PEBank0Q)), peLoadTable,
        "Bank0", "Preload Q=3", NextBank0Q, filled(PEBank0Q))
      checkLoad(tick(bankSel = true, q = filled(-99)), peLoadTable,
        "Bank0", "Hold; QLoadEn=0", filled(PEBank0Q), filled(PEBank0Q))

      def runPEInputs(bank: String, bankSel: Boolean, q: Int, cases: Vector[PEInput],
                      before: Vector[Int], forward: Vector[Int], loadNext: Boolean): Unit = {
        for (step <- 0 until cases.length + TotalPECount - 1) {
          val inputs = Vector.tabulate(TotalPECount)(lane => cases.lift(step - lane))
          val psum = inputs.map(_.map(_.psum).getOrElse(0))
          val expected = inputs.map(_.map(c => INT8Golden.mac(q, c.k, BigInt(c.psum))).getOrElse(BigInt(0)))
          val lane = inputs.indexWhere(_.nonEmpty)
          val shown = inputs(lane).get
          val s = tick(bankSel = bankSel, load = loadNext && step == 0, q = forward,
            k0 = cases.lift(step).map(_.k).getOrElse(0), psum = psum)
          checkMac(s, Expected(expected, forward,
            kChain = inputs.last.map(_.k).getOrElse(0), qBefore = if (step == 0) Some(before) else None),
            MacView(bank, lane, "K0", q, shown.k, shown.psum))
        }
      }

      runPEInputs("Bank0", false, PEBank0Q, PEBank0Cases, Bank1Q, filled(PEBank1Q), loadNext = true)
      runPEInputs("Bank1", true, PEBank1Q, PEBank1Cases, filled(PEBank0Q), filled(PENextBank0Q), loadNext = true)
      runPEInputs("Bank0 new", false, PENextBank0Q, PENextBank0Cases, filled(PEBank1Q), filled(PEBank1Q), loadNext = false)
      showGroup(baselineTable, Seq("PE-derived preload/hold and MACs"), baselineStart)
      baselineStart = report.result()

      // 3. Repeat the four original QBlock lanes across the eight-lane row.
      // Exercise both nonzero K inputs together, including an unselected 99.
      val qbLoadTable = loadTable()
      val qbBank0Q = repeatQ(QBlockBank0Cases)
      val qbBank1Q = repeatQ(QBlockBank1Cases)
      val qbNextBank0Q = repeatQ(QBlockNextBank0Cases)
      checkLoad(tick(bankSel = true, load = true, q = qbBank0Q), qbLoadTable,
        "Bank0", "Preload 8 Q lanes", filled(PENextBank0Q), qbBank0Q)
      checkLoad(tick(bankSel = true, q = filled(99)), qbLoadTable,
        "Bank0", "Hold; QLoadEn=0", qbBank0Q, qbBank0Q)

      def runQBlockInputs(bank: String, bankSel: Boolean, cases: Vector[QBlockInput], k: Int,
                          before: Vector[Int], forward: Vector[Int], loadNext: Boolean, useBypass: Boolean): Unit = {
        val bypass = if (useBypass) k else if (loadNext) BypassTransitK else 0
        for (lane <- 0 until TotalPECount) {
          val c = cases(lane % cases.length)
          val psum = ZeroQ.updated(lane, c.psum)
          val s = tick(bankSel = bankSel, load = loadNext && lane == 0, q = forward,
            k0 = if (lane == 0) { if (useBypass) UnselectedK else k } else 0,
            k1 = if (lane == 0) bypass else 0, select = if (useBypass && lane == 0) 1 else 0, psum = psum)
          checkMac(s, Expected(ZeroPSum.updated(lane, INT8Golden.mac(c.q, k, BigInt(c.psum))), forward,
            kChain = if (lane == TotalPECount - 1) k else 0,
            kBypass = if (lane == BlockCount - 1) bypass else 0,
            qBefore = if (lane == 0) Some(before) else None),
            MacView(bank, lane, if (useBypass) "K1" else "K0", c.q, k, c.psum))
        }
      }

      runQBlockInputs("Bank0", false, QBlockBank0Cases, QBlockBank0K,
        filled(PEBank1Q), qbBank1Q, loadNext = true, useBypass = false)
      runQBlockInputs("Bank1", true, QBlockBank1Cases, QBlockBank1K,
        qbBank0Q, qbNextBank0Q, loadNext = true, useBypass = true)
      runQBlockInputs("Bank0 new", false, QBlockNextBank0Cases, QBlockNextBank0K,
        qbBank1Q, qbBank1Q, loadNext = false, useBypass = false)

      tick()
      showGroup(baselineTable, Seq("QBlock-derived load and routing"), baselineStart)

      TU.phase("Common Inputs - Preload Bank0")
      val commonLoadTable = TU.table(Seq("[Bank]" -> 8, "[DUT] Q lanes" -> 29,
        "[Golden] Q lanes" -> 29, "[Matched]" -> 11))
      val preloadStart = report.result()
      val preload = tick(bankSel = true, load = true, q = CommonBank0Q)
      checkLoad(preload, loadTable(), "Bank0", "Common Q preload", qbNextBank0Q, CommonBank0Q)
      showGroup(commonLoadTable, Seq("Bank0", vector(preload.qAfter), vector(CommonBank0Q)), preloadStart)

      val batchSummaries = Vector.newBuilder[BatchSummary]

      def runCommonBatch(bank: String, bankSel: Boolean, qValues: Vector[Int], route: CommonRoute,
                         before: Vector[Int], forward: Vector[Int], loadNext: Boolean): Unit = {
        TU.phase(s"Common $bank - ${route.name}")
        println(s"    Input : Q=${vector(qValues)}; eight consecutive K/PSum inputs; display groups ${vector(ShownCommonInputs)}.")
        println("    Check : All eight PE results for every input, every fill/drain cycle, Q forwarding and both K exits.")
        if (loadNext) println("    Q Load: Load Bank1 during the first Bank0 computation; use Bank1 after the three Bank0 batches.")
        val commonTable = TU.table(Seq("[Input #]" -> 9, "[K0 / K1]" -> 9, "[PSum Base]" -> 11,
          "[DUT] 8 PE results" -> 33, "[Golden] 8 PE results" -> 33, "[Lanes]" -> 9))
        val start = report.result()

        def selectedK(input: Int, lane: Int): Int =
          if (route.split.exists(block => lane / PECount >= block)) CommonInputs(input).k1
          else CommonInputs(input).k0

        def psum(input: Int, lane: Int): Int = CommonInputs(input).psumBase + lane - 3

        val goldenByInput = Vector.tabulate(CommonInputs.length) { input =>
          Vector.tabulate(TotalPECount) { lane =>
            INT8Golden.mac(qValues(lane), selectedK(input, lane), BigInt(psum(input, lane)))
          }
        }
        val observedByInput = Array.fill(CommonInputs.length, TotalPECount)(BigInt(0))
        val captured = Array.fill(CommonInputs.length, TotalPECount)(false)
        val bypassOffset = route.split.map(_ * (PECount - 1)).getOrElse(0)

        for (step <- 0 until CommonInputs.length + TotalPECount - 1) {
          val inputs = Vector.tabulate(TotalPECount)(lane => CommonInputs.lift(step - lane))
          val expected = Vector.tabulate(TotalPECount) { lane =>
            if (inputs(lane).nonEmpty) goldenByInput(step - lane)(lane) else BigInt(0)
          }
          val psumIn = Vector.tabulate(TotalPECount) { lane =>
            if (inputs(lane).nonEmpty) psum(step - lane, lane) else 0
          }
          // A K1 input launched at input+b*(P-1) meets the K0 wave at QB b
          // at input+b*P. The select remains high for all eight input groups.
          val bypassInput = CommonInputs.lift(step - bypassOffset).map(_.k1).getOrElse(0)
          val select = route.split.filter { block =>
            val input = step - block * PECount
            input >= 0 && input < CommonInputs.length
          }.map(block => 1 << block).getOrElse(0)
          val loading = loadNext && step == 0
          val sample = tick(bankSel = bankSel, load = loading, q = if (loading) forward else ZeroQ,
            k0 = CommonInputs.lift(step).map(_.k0).getOrElse(0), k1 = bypassInput,
            select = select, psum = psumIn)

          val mismatchedLane = sample.psum.zip(expected).indexWhere { case (actual, golden) => actual != golden }
          val lane = if (mismatchedLane >= 0 && inputs(mismatchedLane).nonEmpty) mismatchedLane
            else inputs.indexWhere(_.nonEmpty)
          val input = step - lane
          val kChain = if (inputs.last.nonEmpty) selectedK(step - TotalPECount + 1, TotalPECount - 1) else 0
          val kBypass = CommonInputs.lift(step - bypassOffset - BlockCount + 1).map(_.k1).getOrElse(0)
          checkMac(sample, Expected(expected, forward, kChain, kBypass,
            qBefore = Some(if (loading) before else forward)),
            MacView(s"$bank #$input", lane, if (route.split.exists(block => lane / PECount >= block)) "K1" else "K0",
              qValues(lane), selectedK(input, lane), psum(input, lane)))

          for (lane <- 0 until TotalPECount if inputs(lane).nonEmpty) {
            val input = step - lane
            observedByInput(input)(lane) = sample.psum(lane)
            captured(input)(lane) = true
          }
        }

        require(captured.forall(_.forall(identity)), "Not every common input reached every PE")
        ShownCommonInputs.foreach { input =>
          val observed = observedByInput(input).toVector
          val golden = goldenByInput(input)
          val matched = observed.zip(golden).count { case (actual, expected) => actual == expected }
          val stimulus = CommonInputs(input)
          commonTable.row(Seq(input, s"${stimulus.k0} / ${stimulus.k1}", stimulus.psumBase,
            vector(observed), vector(golden), s"$matched/$TotalPECount"), observed == golden)
        }

        val matchedMacs = goldenByInput.indices.map { input =>
          observedByInput(input).zip(goldenByInput(input)).count { case (actual, expected) => actual == expected }
        }.sum
        val end = report.result()
        batchSummaries += BatchSummary(bank, route.name, matchedMacs,
          end.checked - start.checked, end.failed - start.failed)
      }

      CommonRoutes.zipWithIndex.foreach { case (route, index) =>
        runCommonBatch("Bank0", false, CommonBank0Q, route,
          before = if (index == 0) qbBank1Q else CommonBank1Q,
          forward = CommonBank1Q, loadNext = index == 0)
      }
      CommonRoutes.foreach { route =>
        runCommonBatch("Bank1", true, CommonBank1Q, route,
          before = CommonBank0Q, forward = CommonBank0Q, loadNext = false)
      }

      TU.phase("Common Input Batch Summary")
      val summaryTable = TU.table(Seq("[Bank]" -> 8, "[Routing]" -> 14, "[Input Groups]" -> 14,
        "[MAC Matched]" -> 14, "[Cycle Matched]" -> 16))
      val macsPerBatch = CommonInputs.length * TotalPECount
      batchSummaries.result().foreach { batch =>
        summaryTable.row(Seq(batch.bank, batch.route, CommonInputs.length,
          s"${batch.matchedMacs}/$macsPerBatch",
          s"${batch.checkedCycles - batch.failedCycles}/${batch.checkedCycles}"),
          batch.matchedMacs == macsPerBatch && batch.checkedCycles > 0 && batch.failedCycles == 0)
      }
      sleep(50)
    }
  }
}
