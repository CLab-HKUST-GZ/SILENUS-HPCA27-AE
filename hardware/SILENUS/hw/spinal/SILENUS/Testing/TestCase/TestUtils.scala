package SILENUS.Testing.TestCase

import scala.util.control.NonFatal


case class TestResult(
                       name: String,
                       checked: Int,
                       failed: Int,
                       error: Option[String] = None,
                     ) {
  require(checked >= 0 && failed >= 0 && failed <= checked)

  def passed: Int = checked - failed
  def isSuccess: Boolean = checked > 0 && failed == 0 && error.isEmpty
  def status: String =
    if (error.nonEmpty) "ERROR"
    else if (checked == 0) "EMPTY"
    else if (failed > 0) "FAIL"
    else "PASS"

  // Called by an individual test's main(), after its summary has been printed.
  def requireSuccess(): Unit = {
    if (!isSuccess) {
      throw new AssertionError(
        s"$name: $status ($checked checked, $failed failed)" +
          error.map(message => s"; $message").getOrElse("")
      )
    }
  }
}


// One report per module run. A check can compare several related signals.
final class TestReport(val name: String) {
  private var checkedCount = 0
  private var failedCount = 0

  def check(
             table: TU.ResultTable,
             cells: => Seq[Any],
             isCorrect: Boolean,
             details: => Seq[(String, Any)] = Seq.empty,
             showSuccess: Boolean = true,
           ): Boolean = {
    // Bulk checks still count every comparison and always print failures.
    if (showSuccess || !isCorrect) table.row(cells, isCorrect)
    checkedCount += 1
    if (!isCorrect) {
      failedCount += 1
      details.foreach { case (signal, value) =>
        println(s"    [Detail] $signal: $value")
      }
    }
    isCorrect
  }

  def result(error: Option[String] = None): TestResult =
    TestResult(name, checkedCount, failedCount, error)
}


// Test Utils: UniCore-style presentation shared by the three functional tests.
object TU {
  val LineWidth = 120

  private val Reset = "\u001B[0m"
  private val Green = "\u001B[32m"
  private val Red = "\u001B[31m"
  private val AnsiColor = "\u001B\\[[0-9;]*m".r

  private def colored(text: String, correct: Boolean, useColor: Boolean): String =
    if (useColor) s"${if (correct) Green else Red}$text$Reset" else text

  private def pad(value: Any, width: Int): String = {
    val text = value.toString
    val visibleLength = AnsiColor.replaceAllIn(text, "").length
    text + " " * math.max(0, width - visibleLength)
  }

  def checkResult(isCorrect: Boolean, useColor: Boolean = true): String =
    colored(if (isCorrect) "√ Correct" else "× Incorrect", isCorrect, useColor)

  def header(title: String, notes: Seq[(String, String)], width: Int = LineWidth): Unit = {
    require(width > 0)
    println(s"\n${"=" * width}")
    println(s"[Test] $title")
    println("-" * width)
    println("[*] NOTE:")
    val keyWidth = notes.map(_._1.length).foldLeft(0)(math.max)
    notes.foreach { case (key, value) =>
      println(s"    - ${pad(key, keyWidth)} : $value")
    }
    println(s"${"=" * width}\n")
  }

  def phase(title: String): Unit = println(s"\n[Phase] $title")

  // Events describe stimulus or timing; they do not increment check counts.
  def event(cycle: Int, message: String): Unit =
    println(s"[Event] Cycle $cycle: $message")

  // Widths are minimum visible widths; data is never truncated.
  // The final [Check] column is appended automatically.
  final class ResultTable(columns: Seq[(String, Int)], useColor: Boolean) {
    require(columns.nonEmpty, "A result table needs at least one data column")
    require(columns.forall(_._2 > 0), "Column widths must be positive")

    private val allColumns = (columns :+ ("[Check]" -> 11)).map {
      case (label, width) => label -> math.max(label.length, width)
    }

    def header(): Unit = {
      println(allColumns.map { case (label, width) => pad(label, width) }.mkString(" | "))
      println("-" * (allColumns.map(_._2).sum + 3 * (allColumns.length - 1)))
    }

    def row(cells: Seq[Any], isCorrect: Boolean): Unit = {
      require(cells.length == columns.length, "Cell count must match the data columns")
      val values = cells :+ checkResult(isCorrect, useColor)
      println(values.zip(allColumns).map { case (value, (_, width)) => pad(value, width) }.mkString(" | "))
    }
  }

  def table(columns: Seq[(String, Int)], useColor: Boolean = true): ResultTable = {
    val result = new ResultTable(columns, useColor)
    result.header()
    result
  }

  // Each invocation owns its counters, including repeated runs in the sbt shell.
  // Numerical mismatches accumulate; compilation/simulation exceptions end this module.
  def runModule(name: String, useColor: Boolean = true)(body: TestReport => Unit): TestResult = {
    val report = new TestReport(name)
    val result = try {
      body(report)
      report.result()
    } catch {
      case NonFatal(cause) =>
        val message = s"${cause.getClass.getSimpleName}: ${Option(cause.getMessage).getOrElse("")}"
        println(s"[Error] $name: $message")
        cause.printStackTrace(System.out)
        report.result(Some(message))
    }
    moduleSummary(result, useColor)
    result
  }

  def moduleSummary(result: TestResult, useColor: Boolean = true): Unit = {
    println(s"\n[Summary] ${result.name}")
    println(s"    Checked : ${result.checked}")
    println(s"    Passed  : ${result.passed}")
    println(s"    Failed  : ${result.failed}")
    println(s"    Result  : ${colored(result.status, result.isSuccess, useColor)}")
    if (result.checked == 0) println("    Note    : No checks were executed.")
    result.error.foreach(message => println(s"    Error   : $message"))
  }

  // The suite calls this after collecting all module results. Throws on failure
  // so that sbt/runMain returns a nonzero exit status, including an empty suite.
  def finishSuite(results: Seq[TestResult], useColor: Boolean = true): Unit = {
    println(s"\n${"=" * LineWidth}")
    println("[Summary] SILENUS Functional Tests")
    val nameWidth = results.map(_.name.length).foldLeft(24)(math.max)
    println(s"${pad("Test Module", nameWidth)} | ${pad("Checked", 8)} | ${pad("Passed", 8)} | ${pad("Failed", 8)} | Result")
    println("-" * LineWidth)
    results.foreach { result =>
      println(s"${pad(result.name, nameWidth)} | ${pad(result.checked, 8)} | ${pad(result.passed, 8)} | ${pad(result.failed, 8)} | ${colored(result.status, result.isSuccess, useColor)}")
    }
    val isSuccess = results.nonEmpty && results.forall(_.isSuccess)
    println("-" * LineWidth)
    println(s"${pad("Total", nameWidth)} | ${pad(results.map(_.checked).sum, 8)} | ${pad(results.map(_.passed).sum, 8)} | ${pad(results.map(_.failed).sum, 8)} | ${colored(if (isSuccess) "PASS" else "FAIL", isSuccess, useColor)}")
    println("=" * LineWidth)
    if (!isSuccess) {
      val reason = if (results.isEmpty) "No test modules were executed"
        else results.filterNot(_.isSuccess).map(r => s"${r.name}: ${r.status}").mkString(", ")
      throw new AssertionError(s"SILENUS functional tests failed: $reason")
    }
  }
}
