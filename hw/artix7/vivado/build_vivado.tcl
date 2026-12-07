# Build the EDGE Artix-7 bitstream around a FINN stitched IP.
#
#   vivado -mode batch -source hw/artix7/vivado/build_vivado.tcl \
#          -tclargs artifacts/hw_builds/artix7/a_base_1300 [jobs]
#
# Outputs in <build>/vivado/:
#   <name>.bit             program over JTAG (Vivado Hardware Manager)
#   <name>.bin             for the Quad-SPI flash (boots on power-up)
#   reports/*.rpt          utilisation (also hierarchical), timing, power
#   summary.json           key numbers for the host notebook

if {[llength $argv] < 1} { error "usage: -tclargs <artix build dir> ?jobs?" }
set build_dir [file normalize [lindex $argv 0]]
set jobs [expr {[llength $argv] > 1 ? [lindex $argv 1] : 4}]
set here [file dirname [file normalize [info script]]]
set hw   [file dirname $here]

source [file join $build_dir finn_ip.tcl]
set name $FINN_BUILD_NAME
set out  [file join $build_dir vivado]
file mkdir $out
file mkdir [file join $out reports]

puts "== FINN build : $name"
puts "== part       : $FINN_PART"
puts "== IP repo    : $FINN_IP_REPO"
puts "== VLNV       : $FINN_VLNV"
puts "== generics   : $FINN_GENERICS"

# The FINN IP wraps one sub-IP per layer (HLS cores). Their repositories are listed
# in FINN's stitch script; Vivado needs them too, or child IP generation fails.
proc finn_child_repos {build_dir} {
    set repos {}
    set cands [glob -nocomplain [file join $build_dir stitched_ip *.tcl]]
    foreach f $cands {
        set fh [open $f r]; set txt [read $fh]; close $fh
        foreach tok [regexp -all -inline {[^\s\[\]\{\}\"]+} $txt] {
            if {[string index $tok 0] ne "/"} { continue }
            if {![regexp {code_gen_ipgen_|/impl/ip$|/ip_repo|_ip_repo} $tok]} { continue }
            if {[file isdirectory $tok] && [lsearch -exact $repos $tok] < 0} { lappend repos $tok }
        }
    }
    return $repos
}
set child_repos [finn_child_repos $build_dir]
if {[info exists ::env(FINN_EXTRA_IP_REPOS)]} {
    foreach p [split $::env(FINN_EXTRA_IP_REPOS) ":"] { if {$p ne ""} { lappend child_repos $p } }
}
puts "== child IP repos: [llength $child_repos]"
foreach r $child_repos { puts "     $r" }
if {[llength $child_repos] == 0} {
    puts "WARNING: no FINN sub-IP repositories found in $build_dir/stitched_ip/*.tcl"
}

create_project -force ${name}_edge [file join $out proj] -part $FINN_PART
set_property target_language Verilog [current_project]
set_property ip_repo_paths [concat [list $FINN_IP_REPO] $child_repos] [current_project]
update_ip_catalog -rebuild

# FINN accelerator
create_ip -vlnv $FINN_VLNV -module_name finn_design_0
set xci [get_files finn_design_0.xci]
if {[get_property IS_LOCKED [get_ips finn_design_0]]} {
    puts "== IP locked (Vivado version differs?) -> upgrading"
    upgrade_ip [get_ips finn_design_0]
}
generate_target all $xci
create_ip_run $xci

# glue RTL + constraints
add_files [list \
    [file join $hw rtl top_artix7.v] \
    [file join $hw rtl finn_host_if.v] \
    [file join $hw rtl uart.v] \
    [file join $hw rtl display.v]]
add_files -fileset constrs_1 [file join $hw constraints edge_artix7.xdc]
set_property top top_artix7 [current_fileset]

set gen {}
foreach kv [split $FINN_GENERICS " "] { if {$kv ne ""} { lappend gen $kv } }
set_property generic $gen [current_fileset]

# runs
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synthesis failed" }
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed" }

open_run impl_1
set rpt [file join $out reports]
report_utilization -file [file join $rpt utilization.rpt]
report_utilization -hierarchical -hierarchical_depth 3 -file [file join $rpt utilization_hier.rpt]
report_timing_summary -max_paths 20 -file [file join $rpt timing_summary.rpt]
report_power -file [file join $rpt power.rpt]
report_clock_utilization -file [file join $rpt clocks.rpt]

# bitstream + flash image
set bit [glob [file join $out proj ${name}_edge.runs impl_1 *.bit]]
file copy -force $bit [file join $out ${name}.bit]
write_cfgmem -force -format bin -interface SPIx4 -size 8 \
    -loadbit "up 0x0 [file join $out ${name}.bit]" -file [file join $out ${name}.bin]

# summary.json
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set util_top  [report_utilization -return_string]
set util_finn [report_utilization -cells [get_cells u_finn] -return_string]
proc grab {txt key} {
    foreach line [split $txt "\n"] {
        if {[regexp "^\\|\\s*${key}\\s*\\|\\s*(\[0-9.\]+)" $line -> v]} { return $v }
    }
    return -1
}
set power_txt [report_power -return_string]
regexp {Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)} $power_txt -> p_total
regexp {Dynamic \(W\)\s*\|\s*([0-9.]+)} $power_txt -> p_dyn
if {![info exists p_total]} { set p_total -1 }
if {![info exists p_dyn]} { set p_dyn -1 }
set fh [open [file join $out summary.json] w]
puts $fh "\{"
puts $fh "  \"name\": \"$name\", \"part\": \"$FINN_PART\", \"clk_mhz\": $FINN_CLK_MHZ,"
puts $fh "  \"wns_ns\": $wns,"
puts $fh "  \"total\": \{\"LUT\": [grab $util_top {Slice LUTs\*?}], \"FF\": [grab $util_top {Slice Registers}], \"BRAM_tiles\": [grab $util_top {Block RAM Tile}], \"DSP\": [grab $util_top DSPs]\},"
puts $fh "  \"finn\": \{\"LUT\": [grab $util_finn {Slice LUTs\*?}], \"FF\": [grab $util_finn {Slice Registers}], \"BRAM_tiles\": [grab $util_finn {Block RAM Tile}], \"DSP\": [grab $util_finn DSPs]\},"
puts $fh "  \"power_w_vivado_estimate\": \{\"total\": $p_total, \"dynamic\": $p_dyn\}"
puts $fh "\}"
close $fh

puts "=================================================================="
puts " bitstream : [file join $out ${name}.bit]"
puts " flash bin : [file join $out ${name}.bin]"
puts " WNS       : $wns ns  (must be >= 0)"
puts " summary   : [file join $out summary.json]"
puts "=================================================================="
if {$wns < 0} { puts "WARNING: timing not met - lower the clock (rebuild FINN with --clk-ns 12.5)" }
