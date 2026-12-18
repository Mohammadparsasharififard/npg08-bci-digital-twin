// NPG-08 non-magnetic semi-dry (self-hydrating) electrode — Phase 4
//
// Parametric OpenSCAD model of the self-hydrating semi-dry EEG electrode:
//   - Ag/AgCl sintered pellet sensing interface
//   - conductive-silicone spring slot (zero steel/nickel — MRI/MEG safe)
//   - sterile saline reservoir with a controlled-wick feed to the pellet
//   - snap connector to the harness (plastic + Ag/AgCl, no ferromagnetics)
//
// Open in OpenSCAD (https://openscad.org) and render with F6, or:
//   openscad -o electrode.stad -D "render_res=128" semi_dry_electrode.scad
//
// Units: millimeters.

/* [Global] */
// overall electrode diameter (scalp-contact flange)
flange_dia        = 16.0;
// flange thickness
flange_th         = 2.4;
// housing cup outer diameter
cup_od            = 13.0;
// housing cup wall thickness
wall_th           = 1.6;
// total housing height above the flange
cup_height        = 11.0;

/* [Sensing interface] */
// Ag/AgCl sintered pellet diameter
pellet_dia        = 8.0;
// pellet thickness
pellet_th         = 2.0;
// ceramic wick bore (controlled saline feed) diameter
wick_dia          = 1.2;

/* [Reservoir] */
// reservoir inner diameter
reservoir_dia     = 8.6;
// reservoir depth
reservoir_depth   = 6.5;
// reservoir fill port diameter
fill_port_dia      = 3.0;

/* [Silicone spring] */
// conductive silicone spring slot width (square)
spring_width      = 6.0;
// spring slot depth
spring_depth       = 4.0;
// slot clearance around the pellet carrier
spring_clearance  = 0.4;

/* [Connector] */
// snap stud diameter
snap_dia          = 6.0;
// snap stud height
snap_height       = 3.5;

/* [Quality] */
$fn = 64;
render_res        = 64;

// ---------------------------------------------------------------------------
// main housing: flange + cup with internal reservoir and wick bore
// ---------------------------------------------------------------------------
module electrode_housing() {
    difference() {
        union() {
            // scalp-contact flange (domed edge for comfort)
            cylinder(d = flange_dia, h = flange_th);
            translate([0, 0, flange_th])
                cylinder(d = cup_od, h = cup_height);
            // snap stud on top
            translate([0, 0, flange_th + cup_height])
                cylinder(d = snap_dia, h = snap_height);
        }
        // saline reservoir
        translate([0, 0, flange_th + cup_height - reservoir_depth])
            cylinder(d = reservoir_dia, h = reservoir_depth + 0.1);
        // fill port through the snap stud
        translate([0, 0, flange_th + cup_height - 1.0])
            cylinder(d = fill_port_dia, h = cup_height + snap_height + 1.0);
        // wick bore: pellet face -> reservoir
        translate([0, 0, flange_th - pellet_th])
            cylinder(d = wick_dia, h = pellet_th + 1.0);
        // pellet pocket in the flange underside
        translate([0, 0, -0.1])
            cylinder(d = pellet_dia, h = pellet_th + 0.1);
        // silicone spring slot around the pellet pocket
        translate([0, 0, pellet_th - 0.1])
            cylinder(
                d1 = pellet_dia + 2 * spring_clearance,
                d2 = spring_width,
                h = spring_depth
            );
    }
}

// ---------------------------------------------------------------------------
// Ag/AgCl pellet (sintered, non-magnetic)
// ---------------------------------------------------------------------------
module agcl_pellet() {
    color("Silver") cylinder(d = pellet_dia, h = pellet_th);
}

// ---------------------------------------------------------------------------
// conductive silicone spring: replaces the steel coil spring used in
// classic semi-dry electrodes (this is the non-magnetic requirement)
// ---------------------------------------------------------------------------
module silicone_spring() {
    // conical silicone body: compresses under scalp pressure to keep the
    // pellet in constant, gentle contact
    color("DimGray")
    difference() {
        cylinder(d1 = spring_width, d2 = pellet_dia + 2 * spring_clearance,
                 h = spring_depth);
        translate([0, 0, -0.1])
            cylinder(d = pellet_dia + 2 * spring_clearance, h = spring_depth + 0.2);
    }
}

// ---------------------------------------------------------------------------
// assembly view (exploded along z)
// ---------------------------------------------------------------------------
module electrode_assembly(explode = 6) {
    electrode_housing();
    translate([0, 0, -explode]) agcl_pellet();
    translate([0, 0, pellet_th + explode])
        silicone_spring();
}

// default render: the full assembly
electrode_assembly(explode = 0);

// Printable single-part variants (uncomment for manufacturing):
// electrode_housing();
// agcl_pellet();
// silicone_spring();
