# Extract report data from a routed EDGE Artix-7 build (placement per FINN layer,
# hierarchical utilisation, hierarchical power, timing paths).
#
#   vivado -mode batch -nojournal -nolog -source hw/artix7/vivado/collect_report_data.tcl \
#          -tclargs artifacts/hw_builds/artix7/a_base
#
# Output: <build>/vivado/report_data/
#   placement.csv     block,category,col,row,tile_type     (one row per occupied tile)
#   device_tiles.csv  col,row,tile_type                    (CLB/BRAM/DSP columns of the part)
#   blocks.csv        block,category,path,n_cells
#   util_hier.rpt     report_utilization -hierarchical (depth 5)
#   power_hier.rpt    report_power -hierarchical_depth 5
#   timing_paths.rpt  10 worst setup paths
#   clock.rpt / drc.rpt

if {[llength $argv] < 1} { error "usage: -tclargs <artix build dir>" }
set build_dir [file normalize [lindex $argv 0]]
set name [file tail $build_dir]
set runs [file join $build_dir vivado proj ${name}_edge.runs impl_1]
set dcp ""
foreach c {top_artix7_postroute_physopt.dcp top_artix7_routed.dcp} {
    if {[file exists [file join $runs $c]]} { set dcp [file join $runs $c]; break }
}
if {$dcp eq ""} { error "no routed checkpoint in $runs" }
set out [file join $build_dir vivado report_data]
file mkdir $out
puts "== $name : $dcp"
open_checkpoint $dcp

proc category {n} {
    if {[regexp {^MVAU|^VVAU} $n]} { return "MVAU (matrix-vector)" }
    if {[regexp {^Thresholding} $n]} { return "Thresholding" }
    if {[regexp {^ConvolutionInputGenerator} $n]} { return "Sliding window" }
    if {[regexp {^StreamingFIFO} $n]} { return "FIFO" }
    if {[regexp {^StreamingDataWidthConverter} $n]} { return "Width converter" }
    if {[regexp {^FMPadding|^Pool|^GlobalAccPool|^StreamingMaxPool|^Elementwise|^ChannelwiseOp|^LabelSelect} $n]} { return "Pool / pad / misc" }
    return "Host glue"
}

# --- FINN layer blocks: shallowest hierarchical cell named <Op>_<hls|rtl>_<n>
set cand [get_cells -quiet -hierarchical -regexp -filter {IS_PRIMITIVE==0} {[A-Za-z]+_(hls|rtl)_[0-9]+}]
set cand [lsort -command {apply {{a b} {expr {[string length $a] - [string length $b]}}}} $cand]
set blocks {}
foreach c $cand {
    set dup 0
    foreach k $blocks { if {[string first "$k/" $c] == 0} { set dup 1; break } }
    if {!$dup} { lappend blocks $c }
}
# host glue blocks
foreach g {u_host u_rx u_tx u_cls u_seg u_lcd} {
    set gc [get_cells -quiet $g]
    if {[llength $gc]} { lappend blocks $gc }
}
puts "== [llength $blocks] blocks"

set fp [open [file join $out placement.csv] w]
set fb [open [file join $out blocks.csv] w]
puts $fp "block,category,col,row,tile_type"
puts $fb "block,category,path,n_cells"
foreach b $blocks {
    set short [lindex [split $b /] end]
    set cat [category $short]
    current_instance -quiet
    current_instance -quiet $b
    set prims [get_cells -quiet -hierarchical -filter {IS_PRIMITIVE==1 && STATUS!="UNPLACED"}]
    current_instance -quiet
    puts $fb "$short,$cat,$b,[llength $prims]"
    if {![llength $prims]} { continue }
    set sites [get_sites -quiet -of_objects $prims]
    set tiles [get_tiles -quiet -of_objects $sites]
    foreach t $tiles {
        puts $fp "$short,$cat,[get_property COLUMN $t],[get_property ROW $t],[get_property TYPE $t]"
    }
}
close $fp
close $fb

# --- device background (logic/BRAM/DSP columns)
set fd [open [file join $out device_tiles.csv] w]
puts $fd "col,row,tile_type"
foreach t [get_tiles -quiet -regexp {(CLBL[LM]_[LR]|BRAM_[LR]|DSP_[LR])_X[0-9]+Y[0-9]+}] {
    puts $fd "[get_property COLUMN $t],[get_property ROW $t],[get_property TYPE $t]"
}
close $fd

# --- reports
report_utilization -hierarchical -hierarchical_depth 5 -file [file join $out util_hier.rpt]
report_utilization -file [file join $out util_top.rpt]
catch { report_power -hierarchical_depth 5 -file [file join $out power_hier.rpt] }
report_timing -max_paths 10 -nworst 1 -delay_type max -file [file join $out timing_paths.rpt]
report_timing_summary -file [file join $out timing_summary.rpt]
catch { report_clock_utilization -file [file join $out clock.rpt] }
puts "== done -> $out"
