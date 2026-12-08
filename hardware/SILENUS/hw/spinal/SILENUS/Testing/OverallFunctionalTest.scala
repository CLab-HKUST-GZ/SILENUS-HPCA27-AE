package SILENUS.Testing

import SILENUS.Testing.TestCase.{TU, Test_MSA_Row_INT8, Test_MSA_SA_INT8, Test_PAC_PE_INT8}


object OverallFunctionalTest {
  def main(args: Array[String]): Unit = {
    TU.header("SILENUS Functional Tests", Seq(
      "Modules" -> "Three functional tests with independent DUT/Golden comparisons.",
      "Order" -> "PAC PE -> MSA Row -> MSA SA.",
      "Output" -> "Per-module comparison tables followed by the combined summary.",
      "Result" -> "Every module must pass; failed, errored or empty modules give a nonzero exit status."
    ))

    // runAll returns a result even after a mismatch or a nonfatal simulation
    // error, so subsequent modules execute before the suite makes its decision.
    val results = Seq(
      Test_PAC_PE_INT8.runAll(),
      Test_MSA_Row_INT8.runAll(),
      Test_MSA_SA_INT8.runAll()
    )

    TU.finishSuite(results)
  }
}
