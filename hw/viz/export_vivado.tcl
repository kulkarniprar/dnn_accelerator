# Export thesis material from a FINN Vivado project (batch, no GUI). Run on the HOST:
#   source /tools/Xilinx/Vivado/2024.2/settings64.sh
#   vivado -mode batch -nojournal -nolog -source hw/viz/export_vivado.tcl \
#          -tclargs <path/to/finn_zynq_link.xpr> <output dir>
# Writes: utilization.rpt, utilization_hier.rpt (per FINN layer), timing_summary.rpt,
#         power.rpt, block_design.svg / .pdf (Zynq + DMA + accelerator), summary.txt
if {[llength $argv] < 2} { puts "usage: -tclargs <xpr> <outdir>"; exit 1 }
set xpr    [lindex $argv 0]
set outdir [lindex $argv 1]
file mkdir $outdir
open_project $xpr

# --- block design diagram (system architecture figure)
set bds [get_files -quiet -all *.bd]
if {[llength $bds] > 0} {
  open_bd_design [lindex $bds 0]
  catch { write_bd_layout -force -format svg -orientation landscape [file join $outdir block_design.svg] }
  catch { write_bd_layout -force -format pdf -orientation landscape [file join $outdir block_design.pdf] }
  close_bd_design [current_bd_design]
}

# --- implemented design reports
set impl [lindex [get_runs -filter {IS_IMPLEMENTATION}] 0]
open_run $impl
report_utilization -file [file join $outdir utilization.rpt]
report_utilization -hierarchical -hierarchical_depth 8 -file [file join $outdir utilization_hier.rpt]
report_timing_summary -max_paths 10 -file [file join $outdir timing_summary.rpt]
report_power -file [file join $outdir power.rpt]

# --- one-line summary
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set clk [lindex [get_clocks] 0]
set period [get_property PERIOD $clk]
set fh [open [file join $outdir summary.txt] w]
puts $fh "project: $xpr"
puts $fh "part: [get_property PART [current_project]]"
puts $fh "clock: $clk period ${period} ns"
puts $fh "WNS (setup): $wns ns"
if {$wns ne ""} { puts $fh [format "achievable clock ~ %.1f MHz" [expr {1000.0 / ($period - $wns)}]] }
close $fh
puts "exported to $outdir"
exit
