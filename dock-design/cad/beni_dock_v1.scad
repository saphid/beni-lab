// ============================================================================
// BeniDock v1 — Parametric Autonomous Charging & Docking Station
// For Mondo Robotics Beni (LZ110 / LZ100)
//
// All robot reference envelopes derived directly from official MIT-licensed
// Mondo-Robotics/Open-Beni 3D meshes, URDF, and MJCF:
//   - Wheel OD: 72.6 mm visual (76.0 mm collision; off-road ~80 mm)
//   - Wheel outer-to-outer width: 203.0 mm (±101.5 mm)
//   - Wheel inner-to-inner gap:   159.2 mm (±79.6 mm)
//   - Shin (L2/R2) inner gap:     128.0 mm (±64.0 mm)
//   - Base flat belly:             54.1 mm wide × 69.2 mm long, 45° flanks to 78.6 mm
//   - Belly height standing:       71.0 mm (default Z_hip=110 mm), ~92 mm tall stance
//   - Belly height folded:        ~23–29 mm (rests squarely onto 42 mm pedestal)
//   - Wheel axle X rel. to hip:   -13.1 mm (default standing)
//   - Front nose X rel. to hip:   +68.1 mm (stereo cams at Z=94 mm, Y=±30 mm)
//   - Head camera height:         ~185 mm standing (155° FOV OV50H)
//
// Coordinate frame (Right-handed, mm):
//   X = Forward (robot drives in +X direction toward backboard; X=0 is hip when docked)
//   Y = Lateral (left +Y, right -Y; Y=0 is centerline)
//   Z = Up (Z=0 is floor)
// ============================================================================

/* [Print Selection] */
// Which part to export: "assembly", "base", "pedestal", "pogo_cartridge", "backboard", "usbc_arm"
part = "assembly";

/* [Robot Envelope Parameters (from Open-Beni)] */
wheel_outer_span   = 203.0;  // Outer face to outer face of tires (mm)
wheel_od           = 78.0;   // Clearance diameter (72.6mm stock / 76mm URDF / 78mm margin)
wheel_width        = 24.0;   // Tire width + side margin (stock 21.8mm)
wheel_x_docked     = -13.1;  // Wheel axle X relative to hip when docked
nose_x_docked      = 68.1;   // Front nose X relative to hip
belly_flat_w       = 54.0;   // Flat belly width (mm)
belly_full_w       = 78.6;   // Full base_link width above chamfers (mm)
shin_inner_gap     = 128.0;  // Clear width between L2/R2 shins (mm)

/* [Caliper-Calibrated Bottom Contact Parameters — MEASURE ON PHYSICAL BENI] */
// Re-export ONLY `pogo_cartridge` (~6g, 15 min print) after calipering your unit!
pogo_center_x      = -5.0;   // Center of contact array along X relative to hip (mm)
pogo_count         = 2;      // Number of contacts (2 = V+/GND; set 3 or 4 if sense/ID pins exist)
pogo_pitch_y       = 18.0;   // Center-to-center lateral spacing between contacts (mm)
pogo_orientation   = "lateral"; // "lateral" (along Y) or "longitudinal" (along X)
pogo_barrel_od     = 3.2;    // Pogo barrel outer diameter + 0.2mm print tolerance (e.g. 5A high-current pogo)
pogo_free_protrude = 3.5;    // Uncompressed pogo tip protrusion above cradle pad (mm)

/* [Dock Chassis Dimensions] */
base_thick         = 8.0;    // Main floor plate thickness (mm)
channel_clearance  = 5.0;    // Total extra width on wheel guide pocket (2.5mm/side)
wall_thick         = 7.0;    // Outer guide rail thickness (mm)
wall_height        = 28.0;   // Outer guide rail height (mm)
funnel_extra_y     = 15.0;   // Funnel flare per side at entry (+30mm total capture; 252mm total W fits 256mm bed!)
dock_x_front       = 112.0;  // Front edge of base (supports backboard rear gussets fully; 238mm total L)
dock_x_rear        = -126.0; // Rear entry ramp tip (total footprint: 238 × 252 mm — 1-piece 256mm bed!)
ramp_len           = 38.0;   // Low-angle 10-deg entry ramp length (mm)

/* [Central Belly Pedestal (Option A)] */
pedestal_w         = 62.0;   // Fits inside 128mm shin gap with 33mm clearance/side!
pedestal_len       = 96.0;   // Spans flat belly (69mm) with generous fore/aft lead-in
pedestal_x_center  = -6.0;   // Centered under flat belly [-40, +29] mm
pedestal_h         = 42.0;   // Standing belly (71mm) clears by 29mm; folded Beni lands squarely!
cartridge_w        = 42.0;   // Replaceable pogo cartridge width (mm)
cartridge_len      = 48.0;   // Replaceable pogo cartridge length (mm)
cartridge_h        = 16.0;   // Replaceable pogo cartridge depth (mm)

/* [Optical Backboard Tower] */
backboard_x        = 82.0;   // Front face of backboard (14mm clear of nose at +68.1mm)
backboard_w        = 176.0;  // Wide enough for M3 flanges + stiff side gussets
backboard_h        = 225.0;  // Covers stereo cams (94mm) + head 4K cam (185mm)
backboard_t        = 10.0;   // Wall thickness (mm)
aruco_top_size     = 80.0;   // Primary head-camera ArUco marker (mm)
aruco_top_z        = 165.0;  // Centered for OV50H head camera
aruco_low_size     = 40.0;   // Close-range stereo-camera ArUco marker (mm)
aruco_low_z        = 94.0;   // Aligned with SC035HGS stereo pair

/* [Fasteners & Electronics] */
m3_insert_d        = 4.6;    // M3 brass heat-set insert bore (mm)
m3_clear_d         = 3.4;    // M3 screw clearance hole (mm)
usbc_wire_ch_w     = 10.0;   // Under-base cable channel width (mm)
usbc_wire_ch_h     = 5.0;    // Under-base cable channel height (mm)

$fn = 48;

// Derived geometry
pocket_inner_half_y = (wheel_outer_span + channel_clearance) / 2.0; // 104.0 mm
pocket_outer_half_y = pocket_inner_half_y + wall_thick;             // 111.0 mm
funnel_inner_half_y = pocket_inner_half_y + funnel_extra_y;         // 126.0 mm
funnel_outer_half_y = funnel_inner_half_y + wall_thick;             // 133.0 mm

// ============================================================================
// MODULE 1: MAIN DRIVE-IN BASEPLATE WITH FUNNEL RAILS & WHEEL DETENTS
// ============================================================================
module dock_base() {
    difference() {
        union() {
            // 1. Main tapered floor plate (entry ramp -> pocket -> backboard flange)
            linear_extrude(height = base_thick)
                polygon([
                    [dock_x_rear + ramp_len, -funnel_outer_half_y],
                    [wheel_x_docked - 26,    -pocket_outer_half_y],
                    [dock_x_front,           -pocket_outer_half_y],
                    [dock_x_front,            pocket_outer_half_y],
                    [wheel_x_docked - 26,     pocket_outer_half_y],
                    [dock_x_rear + ramp_len,  funnel_outer_half_y]
                ]);

            // 2. Smooth 10-degree entry ramp wedge
            hull() {
                translate([dock_x_rear + ramp_len, -funnel_outer_half_y, 0])
                    cube([0.5, 2 * funnel_outer_half_y, base_thick]);
                translate([dock_x_rear, -funnel_outer_half_y, 0])
                    cube([0.5, 2 * funnel_outer_half_y, 1.4]);
            }

            // 3. Left & Right flared self-centering wheel guide walls
            for (sy = [-1, 1]) {
                // Straight docking section wall
                translate([wheel_x_docked - 26, sy > 0 ? pocket_inner_half_y : -pocket_outer_half_y, 0])
                    cube([dock_x_front - (wheel_x_docked - 26), wall_thick, wall_height]);

                // Flared funnel wall from entry to straight section
                hull() {
                    translate([wheel_x_docked - 26, sy * (pocket_inner_half_y + wall_thick/2), wall_height/2])
                        cube([2, wall_thick, wall_height], center=true);
                    translate([dock_x_rear + ramp_len + 2, sy * (funnel_inner_half_y + wall_thick/2), 14/2])
                        cube([2, wall_thick, 14], center=true);
                }

                // Front wheel chock stop (stops tire cleanly at wheel_x_docked)
                translate([wheel_x_docked + wheel_od/2 - 2, sy > 0 ? (pocket_inner_half_y - wheel_width - 4) : -(pocket_inner_half_y), base_thick])
                    cube([12, wheel_width + 4, 14]);
            }

            // 4. Inner subtle wheel-track guide ribs (keeps tires out of pedestal zone)
            for (sy = [-1, 1]) {
                translate([wheel_x_docked - 40, sy * 72 - 3, base_thick])
                    cube([82, 6, 8]);
            }
        }

        // Subtract shallow wheel-seat detent pockets (5mm deep cylindrical trough)
        for (sy = [-1, 1]) {
            translate([wheel_x_docked, sy * 91.0, base_thick + wheel_od/2 - 4.5])
                rotate([90, 0, 0])
                    cylinder(h = wheel_width + 8, d = wheel_od + 2, center = true);
        }

        // Subtract recessed floor cable channel from pedestal center to rear-side exit
        translate([pedestal_x_center - 15, -usbc_wire_ch_w/2, -0.1])
            cube([dock_x_front - pedestal_x_center + 20, usbc_wire_ch_w, usbc_wire_ch_h]);

        // Subtract M3 mounting bores for Central Pedestal (4× M3 heat-set inserts)
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([pedestal_x_center + sx * 36, sy * 22, -0.1])
                cylinder(h = base_thick + 0.2, d = m3_insert_d);
        }

        // Subtract M3 mounting bores for Backboard Tower (4× M3 heat-set inserts)
        for (sy = [-72, -32, 32, 72]) {
            translate([backboard_x + backboard_t/2, sy, -0.1])
                cylinder(h = base_thick + 0.2, d = m3_insert_d);
        }

        // Subtract M3 mounting bores for optional Rear Magnetic USB-C Arm (Option B)
        for (sy = [-24, 24]) {
            translate([dock_x_rear + ramp_len + 10, sy, -0.1])
                cylinder(h = base_thick + 0.2, d = m3_insert_d);
        }

        // Recessed pockets for 6× 15mm adhesive silicone anti-slip feet on underside
        for (pos = [
            [dock_x_front - 14, -92], [dock_x_front - 14, 92],
            [wheel_x_docked, -96],    [wheel_x_docked, 96],
            [dock_x_rear + ramp_len + 8, -110], [dock_x_rear + ramp_len + 8, 110]
        ]) {
            translate([pos[0], pos[1], -0.1])
                cylinder(h = 1.6, d = 16.0);
        }
    }
}

// ============================================================================
// MODULE 2: CENTRAL BELLY SUPPORT PEDESTAL (OPTION A)
// Clears standing Beni (71mm belly) by 29mm; catches folded Beni (~25mm) on 42mm deck
// ============================================================================
module dock_pedestal() {
    ped_body_h = pedestal_h - base_thick; // 34 mm above baseplate
    translate([pedestal_x_center, 0, base_thick])
    difference() {
        union() {
            // Main sloped pedestal block with generous fore/aft lead-in bevels
            hull() {
                translate([0, 0, 1])
                    cube([pedestal_len, pedestal_w, 2], center = true);
                translate([0, 0, ped_body_h - 1])
                    cube([pedestal_len - 18, belly_flat_w + 4, 2], center = true);
            }

            // Subtle 45-deg side cradle rails matching Beni's 45-deg lower body chamfers
            for (sy = [-1, 1]) {
                translate([0, sy * (belly_flat_w/2 + 2.5), ped_body_h])
                    rotate([sy * -45, 0, 0])
                        cube([pedestal_len - 24, 6, 4], center = true);
            }
        }

        // Pocket for quick-swap Pogo Cartridge (top-loading, 2× M3 bolts)
        translate([pogo_center_x - pedestal_x_center, 0, ped_body_h - cartridge_h + 0.5])
            cube([cartridge_len + 0.6, cartridge_w + 0.6, cartridge_h + 1], center = true);

        // Internal electronics cavity (USB-PD decoy + MOSFET interlock + polyfuse)
        translate([0, 0, (ped_body_h - cartridge_h)/2 - 0.5])
            cube([pedestal_len - 24, pedestal_w - 16, ped_body_h - cartridge_h + 2], center = true);

        // Through-hole wire path into baseplate cable channel
        translate([12, 0, -1])
            cylinder(h = ped_body_h, d = 12);

        // 4× M3 mounting flange clearance holes into baseplate
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * 36, sy * 22, -0.5])
                cylinder(h = 12, d = m3_clear_d);
        }

        // 2× M3 heat-set bores for securing Pogo Cartridge
        for (sx = [-1, 1]) {
            translate([pogo_center_x - pedestal_x_center + sx * (cartridge_len/2 + 5), 0, ped_body_h - 8])
                cylinder(h = 9, d = m3_insert_d);
        }
    }
}

// ============================================================================
// MODULE 3: QUICK-SWAP POGO PIN CARTRIDGE (~6g print — adjust after calipering!)
// ============================================================================
module pogo_cartridge() {
    translate([pogo_center_x, 0, pedestal_h - cartridge_h])
    difference() {
        union() {
            // Cartridge body
            translate([0, 0, cartridge_h/2])
                cube([cartridge_len, cartridge_w, cartridge_h], center = true);
            // Retention ears (2× M3 screw tabs)
            translate([0, 0, cartridge_h - 2])
                cube([cartridge_len + 18, 12, 4], center = true);
        }

        // Pogo pin press-fit / solder-cup bores
        for (i = [0 : pogo_count - 1]) {
            offset = (i - (pogo_count - 1) / 2.0) * pogo_pitch_y;
            if (pogo_orientation == "lateral") {
                translate([0, offset, -0.5])
                    cylinder(h = cartridge_h + 2, d = pogo_barrel_od);
            } else {
                translate([offset, 0, -0.5])
                    cylinder(h = cartridge_h + 2, d = pogo_barrel_od);
            }
        }

        // Presence-detect microswitch plunger slot (safety interlock: 0V until Beni sits!)
        translate([-14, 0, -0.5])
            cube([13.0, 6.2, cartridge_h + 2], center = true);

        // Retention ear M3 clearance holes
        for (sx = [-1, 1]) {
            translate([sx * (cartridge_len/2 + 5), 0, cartridge_h - 5])
                cylinder(h = 8, d = m3_clear_d);
        }
    }
}

// ============================================================================
// MODULE 4: OPTICAL BACKBOARD TOWER (ARUCO TARGETS + LED BEACON + BUMPER)
// ============================================================================
module dock_backboard() {
    translate([backboard_x, 0, base_thick])
    difference() {
        union() {
            // Vertical target panel
            translate([0, -backboard_w/2, 0])
                cube([backboard_t, backboard_w, backboard_h - base_thick]);

            // Triangular rear stiffening gussets (left & right)
            for (sy = [-1, 1]) {
                translate([backboard_t, sy * (backboard_w/2 - 12), 0])
                    hull() {
                        cube([2, 8, 95]);
                        translate([18, 0, 0]) cube([2, 8, 6]);
                    }
            }

            // Soft TPU bumper standoffs (outside ±39mm body & ±30mm stereo FOV; catches only thigh shoulders if overdriven)
            for (sy = [-1, 1]) {
                translate([-5, sy * 62 - 6, 108])
                    cube([5, 12, 22]);
            }
        }

        // Recessed frame for Primary Head-Camera ArUco / AprilTag (80×80 mm)
        translate([-0.5, -aruco_top_size/2 - 1, aruco_top_z - base_thick - aruco_top_size/2 - 1])
            cube([2.0, aruco_top_size + 2, aruco_top_size + 2]);

        // Recessed frame for Close-Range Stereo-Camera ArUco Tag (40×40 mm)
        translate([-0.5, -aruco_low_size/2 - 1, aruco_low_z - base_thick - aruco_low_size/2 - 1])
            cube([2.0, aruco_low_size + 2, aruco_low_size + 2]);

        // 3× 5mm LED beacon bores (optional `led_gtsam_pose` alignment beacons)
        for (pos = [[-55, 195], [0, 212], [55, 195]]) {
            translate([-0.5, pos[0], pos[1] - base_thick])
                rotate([0, 90, 0])
                    cylinder(h = backboard_t + 1, d = 5.2);
        }

        // Base mounting bolts (M3)
        for (sy = [-72, -32, 32, 72]) {
            translate([backboard_t/2, sy, -0.5])
                cylinder(h = 16, d = m3_clear_d);
        }
    }
}

// ============================================================================
// MODULE 5: OPTIONAL REAR MAGNETIC USB-C BRIDGE ARM (OPTION B FALLBACK)
// Bolts to rear M3 inserts if using a 24-pin Magnetic Breakaway USB-C PD tip
// ============================================================================
module usbc_magnetic_arm() {
    // Adjustable-height spring-floating carrier for 24-pin magnetic USB-C puck
    arm_x = dock_x_rear + ramp_len + 10;
    translate([arm_x, 0, base_thick])
    difference() {
        union() {
            // Base bolt flange
            translate([-8, -34, 0]) cube([18, 68, 8]);
            // Vertical riser column (clears tires, centered at Y=0)
            translate([-6, -12, 0]) cube([12, 24, 118]);
            // Forward cantilevered spring-puck cradle (adjustable Z slot)
            translate([-6, -16, 98]) cube([42, 32, 20]);
        }
        // Magnetic USB-C puck floating pocket (16×10mm with ±2mm foam compliance)
        translate([22, 0, 108]) cube([16, 18, 12], center = true);
        // Cable relief groove down rear of column
        translate([-7, -3.5, 0]) cube([5, 7, 110]);
        // 2× M3 base mounting holes
        for (sy = [-24, 24]) {
            translate([0, sy, -0.5]) cylinder(h = 10, d = m3_clear_d);
        }
    }
}

// ============================================================================
// DISPATCH
// ============================================================================
if (part == "base") {
    dock_base();
} else if (part == "pedestal") {
    dock_pedestal();
} else if (part == "pogo_cartridge") {
    pogo_cartridge();
} else if (part == "backboard") {
    dock_backboard();
} else if (part == "usbc_arm") {
    usbc_magnetic_arm();
} else {
    color("#3A4252") dock_base();
    color("#2563EB") dock_pedestal();
    color("#F59E0B") pogo_cartridge();
    color("#475569") dock_backboard();
}
