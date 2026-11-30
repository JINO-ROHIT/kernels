	.amdgcn_target "amdgpu9.42-amd-amdhsa-unknown-gfx942"
	.amdhsa_code_object_version 5
	.text
	.globl	v3_lds_padding                  ; -- Begin function v3_lds_padding
	.p2align	8
	.type	v3_lds_padding,@function
v3_lds_padding:                         ; @v3_lds_padding
.Lfunc_begin0:
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.10:
	.file	1 "/root" "05_lds_padding_swizzle.py"
	.loc	1 108 0 prologue_end            ; 05_lds_padding_swizzle.py:108:0
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_branch .LBB0_0
	.loc	1 0 0 is_stmt 0                 ; :0:0
.Ltmp0:
	.p2align	8
; %bb.11:
.LBB0_0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
.Ltmp1:
	.file	2 "/root/.venvs/triton-amd/lib/python3.12/site-packages/triton/language" "standard.py"
	.loc	2 43 13 is_stmt 1               ; standard.py:43:13 @[ 05_lds_padding_swizzle.py:127:17 ]
	s_add_i32 s0, s15, 0x7f
	.loc	2 43 12 is_stmt 0               ; standard.py:43:12 @[ 05_lds_padding_swizzle.py:127:17 ]
	s_ashr_i32 s1, s0, 31
	s_lshr_b32 s1, s1, 25
	s_add_i32 s0, s0, s1
	s_ashr_i32 s0, s0, 7
.Ltmp2:
	.loc	1 129 13 is_stmt 1              ; 05_lds_padding_swizzle.py:129:13
	s_abs_i32 s1, s0
	v_cvt_f32_u32_e32 v2, s1
	s_sub_i32 s18, 0, s1
	s_abs_i32 s17, s16
	v_and_b32_e32 v1, 0x3ff, v0
	v_rcp_f32_e32 v2, v2
	.loc	1 180 15                        ; 05_lds_padding_swizzle.py:180:15
	v_readfirstlane_b32 s7, v1
	.loc	1 129 13                        ; 05_lds_padding_swizzle.py:129:13
	s_xor_b32 s6, s16, s0
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	s_bfe_u32 s3, s7, 0x20006
	.loc	1 129 13                        ; 05_lds_padding_swizzle.py:129:13
	v_mul_f32_e32 v2, 0x4f7ffffe, v2
	v_cvt_u32_f32_e32 v2, v2
	s_ashr_i32 s6, s6, 31
	s_load_dword s2, s[4:5], 0x20
	.loc	1 142 15                        ; 05_lds_padding_swizzle.py:142:15
	v_and_b32_e32 v65, 15, v0
	.loc	1 129 13                        ; 05_lds_padding_swizzle.py:129:13
	v_readfirstlane_b32 s19, v2
	s_mul_i32 s18, s18, s19
	s_mul_hi_u32 s18, s19, s18
	s_add_i32 s19, s19, s18
	s_mul_hi_u32 s18, s17, s19
	s_mul_i32 s19, s18, s1
	s_sub_i32 s17, s17, s19
	s_add_i32 s19, s18, 1
	s_sub_i32 s20, s17, s1
	s_cmp_ge_u32 s17, s1
	s_cselect_b32 s18, s19, s18
	s_cselect_b32 s17, s20, s17
	s_add_i32 s19, s18, 1
	s_cmp_ge_u32 s17, s1
	s_cselect_b32 s1, s19, s18
	s_xor_b32 s1, s1, s6
	s_sub_i32 s1, s1, s6
	.loc	1 130 13                        ; 05_lds_padding_swizzle.py:130:13
	s_mul_i32 s0, s1, s0
	s_sub_i32 s0, s16, s0
	.loc	1 141 15                        ; 05_lds_padding_swizzle.py:141:15
	v_and_b32_e32 v2, 63, v0
	.loc	1 147 22                        ; 05_lds_padding_swizzle.py:147:22
	s_lshl_b32 s24, s1, 7
	.loc	1 148 22                        ; 05_lds_padding_swizzle.py:148:22
	s_lshl_b32 s6, s0, 7
.Ltmp3:
	.loc	2 43 13                         ; standard.py:43:13 @[ 05_lds_padding_swizzle.py:162:23 ]
	s_waitcnt lgkmcnt(0)
	s_add_i32 s2, s2, 31
.Ltmp4:
	.loc	1 141 15                        ; 05_lds_padding_swizzle.py:141:15
	v_lshl_or_b32 v64, s3, 6, v2
	.loc	1 162 5                         ; 05_lds_padding_swizzle.py:162:5
	s_cmp_lt_i32 s2, 32
	s_cbranch_scc1 .LBB0_5
; %bb.1:                                ; %.lr.ph
	.loc	1 0 5 is_stmt 0                 ; 05_lds_padding_swizzle.py:0:5
	s_load_dwordx2 s[18:19], s[4:5], 0x24
.Ltmp5:
	.loc	2 43 12 is_stmt 1               ; standard.py:43:12 @[ 05_lds_padding_swizzle.py:162:23 ]
	s_lshr_b32 s16, s2, 5
.Ltmp6:
	.loc	1 141 15                        ; 05_lds_padding_swizzle.py:141:15
	v_lshrrev_b32_e32 v0, 4, v64
	.loc	1 142 15                        ; 05_lds_padding_swizzle.py:142:15
	v_lshlrev_b32_e32 v2, 1, v65
	.loc	1 141 15                        ; 05_lds_padding_swizzle.py:141:15
	v_or_b32_e32 v3, 0x70, v0
	.loc	1 148 22                        ; 05_lds_padding_swizzle.py:148:22
	s_waitcnt lgkmcnt(0)
	s_mul_i32 s0, s6, s19
	.loc	1 148 14 is_stmt 0              ; 05_lds_padding_swizzle.py:148:14
	s_ashr_i32 s1, s0, 31
	s_lshl_b64 s[0:1], s[0:1], 1
	s_add_u32 s0, s10, s0
	.loc	1 147 22 is_stmt 1              ; 05_lds_padding_swizzle.py:147:22
	s_mul_i32 s10, s24, s18
	.loc	1 148 14                        ; 05_lds_padding_swizzle.py:148:14
	s_addc_u32 s1, s11, s1
	.loc	1 147 14                        ; 05_lds_padding_swizzle.py:147:14
	s_ashr_i32 s11, s10, 31
	s_lshl_b64 s[10:11], s[10:11], 1
	.loc	1 141 15                        ; 05_lds_padding_swizzle.py:141:15
	v_or_b32_e32 v5, 0x60, v0
	v_or_b32_e32 v7, 0x50, v0
	v_or_b32_e32 v9, 64, v0
	v_or_b32_e32 v11, 48, v0
	v_or_b32_e32 v13, 32, v0
	v_or_b32_e32 v15, 16, v0
	.loc	1 151 48                        ; 05_lds_padding_swizzle.py:151:48
	v_mul_lo_u32 v17, v0, s19
	.loc	1 150 17                        ; 05_lds_padding_swizzle.py:150:17
	v_mul_lo_u32 v0, v0, s18
	.loc	1 147 14                        ; 05_lds_padding_swizzle.py:147:14
	s_add_u32 s8, s8, s10
	s_addc_u32 s9, s9, s11
	s_mul_i32 s10, s3, 0x110
	v_add_lshl_u32 v76, v0, v2, 1
	v_and_b32_e32 v0, 48, v1
	s_lshl_b32 s11, s3, 9
	s_lshl_b32 s3, s3, 10
	s_and_b32 s11, s11, 0x400
	v_lshl_or_b32 v0, v65, 6, v0
	s_and_b32 s3, s3, 0x400
	.loc	1 151 48                        ; 05_lds_padding_swizzle.py:151:48
	v_mul_lo_u32 v4, v3, s19
	v_mul_lo_u32 v6, v5, s19
	v_mul_lo_u32 v8, v7, s19
	v_mul_lo_u32 v10, v9, s19
	v_mul_lo_u32 v12, v11, s19
	v_mul_lo_u32 v14, v13, s19
	v_mul_lo_u32 v16, v15, s19
	.loc	1 150 17                        ; 05_lds_padding_swizzle.py:150:17
	v_mul_lo_u32 v3, v3, s18
	v_mul_lo_u32 v5, v5, s18
	v_mul_lo_u32 v7, v7, s18
	v_mul_lo_u32 v9, v9, s18
	v_mul_lo_u32 v11, v11, s18
	v_mul_lo_u32 v13, v13, s18
	v_mul_lo_u32 v15, v15, s18
	v_or_b32_e32 v1, s11, v0
	v_or_b32_e32 v0, s3, v0
	v_add_lshl_u32 v77, v15, v2, 1
	v_add_lshl_u32 v78, v13, v2, 1
	v_add_lshl_u32 v79, v11, v2, 1
	v_add_lshl_u32 v80, v9, v2, 1
	v_add_lshl_u32 v81, v7, v2, 1
	v_add_lshl_u32 v82, v5, v2, 1
	v_add_lshl_u32 v83, v3, v2, 1
	v_add_lshl_u32 v68, v17, v2, 1
	v_add_lshl_u32 v69, v16, v2, 1
	v_add_lshl_u32 v70, v14, v2, 1
	v_add_lshl_u32 v71, v12, v2, 1
	v_add_lshl_u32 v72, v10, v2, 1
	v_add_lshl_u32 v73, v8, v2, 1
	v_add_lshl_u32 v74, v6, v2, 1
	v_add_lshl_u32 v75, v4, v2, 1
	v_lshrrev_b32_e32 v2, 4, v1
	v_lshrrev_b32_e32 v3, 4, v0
	s_add_i32 s34, s10, 0x440
	s_add_i32 s35, s10, 0x880
	s_add_i32 s36, s10, 0xcc0
	s_add_i32 s37, s10, 0x1100
	s_add_i32 s38, s10, 0x1540
	s_add_i32 s39, s10, 0x1980
	s_add_i32 s40, s10, 0x1dc0
	s_add_i32 s25, s10, 0x21f0
	s_add_i32 s26, s10, 0x2630
	s_add_i32 s27, s10, 0x2a70
	s_add_i32 s28, s10, 0x2eb0
	s_add_i32 s29, s10, 0x32f0
	s_add_i32 s30, s10, 0x3730
	s_add_i32 s31, s10, 0x3b70
	s_add_i32 s33, s10, 0x3fb0
	v_and_b32_e32 v2, 0x70, v2
	v_add_u32_e32 v1, 0, v1
	v_and_b32_e32 v3, 0x70, v3
	v_add_u32_e32 v0, 0, v0
	.loc	1 162 5                         ; 05_lds_padding_swizzle.py:162:5
	s_cmp_eq_u32 s16, 1
	v_add_u32_e32 v66, v1, v2
	v_add_u32_e32 v67, v0, v3
	s_cbranch_scc1 .LBB0_6
; %bb.2:                                ; %.lr.ph.new
	.loc	1 0 5 is_stmt 0                 ; 05_lds_padding_swizzle.py:0:5
	v_mov_b32_e32 v4, 0
	.loc	1 162 5                         ; 05_lds_padding_swizzle.py:162:5
	s_and_b32 s3, s16, 0x3fffffe
	s_mov_b32 s19, 0x27000
	s_mov_b32 s18, 0x7ffffffe
	v_mov_b32_e32 v5, v4
	v_mov_b32_e32 v6, v4
	v_mov_b32_e32 v7, v4
	v_mov_b32_e32 v8, v4
	v_mov_b32_e32 v9, v4
	v_mov_b32_e32 v10, v4
	v_mov_b32_e32 v11, v4
	v_mov_b32_e32 v0, v4
	v_mov_b32_e32 v1, v4
	v_mov_b32_e32 v2, v4
	v_mov_b32_e32 v3, v4
	v_mov_b32_e32 v60, v4
	v_mov_b32_e32 v61, v4
	v_mov_b32_e32 v62, v4
	v_mov_b32_e32 v63, v4
	v_mov_b32_e32 v56, v4
	v_mov_b32_e32 v57, v4
	v_mov_b32_e32 v58, v4
	v_mov_b32_e32 v59, v4
	v_mov_b32_e32 v52, v4
	v_mov_b32_e32 v53, v4
	v_mov_b32_e32 v54, v4
	v_mov_b32_e32 v55, v4
	v_mov_b32_e32 v48, v4
	v_mov_b32_e32 v49, v4
	v_mov_b32_e32 v50, v4
	v_mov_b32_e32 v51, v4
	v_mov_b32_e32 v44, v4
	v_mov_b32_e32 v45, v4
	v_mov_b32_e32 v46, v4
	v_mov_b32_e32 v47, v4
	v_mov_b32_e32 v40, v4
	v_mov_b32_e32 v41, v4
	v_mov_b32_e32 v42, v4
	v_mov_b32_e32 v43, v4
	v_mov_b32_e32 v36, v4
	v_mov_b32_e32 v37, v4
	v_mov_b32_e32 v38, v4
	v_mov_b32_e32 v39, v4
	v_mov_b32_e32 v32, v4
	v_mov_b32_e32 v33, v4
	v_mov_b32_e32 v34, v4
	v_mov_b32_e32 v35, v4
	v_mov_b32_e32 v28, v4
	v_mov_b32_e32 v29, v4
	v_mov_b32_e32 v30, v4
	v_mov_b32_e32 v31, v4
	v_mov_b32_e32 v24, v4
	v_mov_b32_e32 v25, v4
	v_mov_b32_e32 v26, v4
	v_mov_b32_e32 v27, v4
	v_mov_b32_e32 v20, v4
	v_mov_b32_e32 v21, v4
	v_mov_b32_e32 v22, v4
	v_mov_b32_e32 v23, v4
	v_mov_b32_e32 v16, v4
	v_mov_b32_e32 v17, v4
	v_mov_b32_e32 v18, v4
	v_mov_b32_e32 v19, v4
	v_mov_b32_e32 v12, v4
	v_mov_b32_e32 v13, v4
	v_mov_b32_e32 v14, v4
	v_mov_b32_e32 v15, v4
.LBB0_3:                                ; =>This Inner Loop Header: Depth=1
	.loc	1 163 9 is_stmt 1               ; 05_lds_padding_swizzle.py:163:9
	s_and_b32 s17, s9, 0xffff
	s_mov_b32 s16, s8
	s_mov_b32 m0, s10
	s_barrier
	buffer_load_dword v76, s[16:19], 0 offen lds
	s_mov_b32 m0, s34
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_mov_b32 s22, s18
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v77, s[16:19], 0 offen lds
	s_mov_b32 m0, s35
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_mov_b32 s23, s19
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v78, s[16:19], 0 offen lds
	s_mov_b32 m0, s36
	s_nop 0
	buffer_load_dword v79, s[16:19], 0 offen lds
	s_mov_b32 m0, s37
	s_nop 0
	buffer_load_dword v80, s[16:19], 0 offen lds
	s_mov_b32 m0, s38
	s_nop 0
	buffer_load_dword v81, s[16:19], 0 offen lds
	s_mov_b32 m0, s39
	s_nop 0
	buffer_load_dword v82, s[16:19], 0 offen lds
	s_mov_b32 m0, s40
	s_nop 0
	buffer_load_dword v83, s[16:19], 0 offen lds
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_and_b32 s17, s1, 0xffff
	s_mov_b32 s16, s0
	s_mov_b32 m0, s25
	s_nop 0
	buffer_load_dword v68, s[16:19], 0 offen lds
	s_mov_b32 m0, s26
	s_nop 0
	buffer_load_dword v69, s[16:19], 0 offen lds
	s_mov_b32 m0, s27
	s_nop 0
	buffer_load_dword v70, s[16:19], 0 offen lds
	s_mov_b32 m0, s28
	s_nop 0
	buffer_load_dword v71, s[16:19], 0 offen lds
	s_mov_b32 m0, s29
	s_nop 0
	buffer_load_dword v72, s[16:19], 0 offen lds
	s_mov_b32 m0, s30
	s_nop 0
	buffer_load_dword v73, s[16:19], 0 offen lds
	s_mov_b32 m0, s31
	s_nop 0
	buffer_load_dword v74, s[16:19], 0 offen lds
	s_mov_b32 m0, s33
	s_nop 0
	buffer_load_dword v75, s[16:19], 0 offen lds
	.loc	1 172 9                         ; 05_lds_padding_swizzle.py:172:9
	s_add_u32 s16, s8, 64
	s_addc_u32 s11, s9, 0
	.loc	1 173 9                         ; 05_lds_padding_swizzle.py:173:9
	s_add_u32 s20, s0, 64
	s_addc_u32 s21, s1, 0
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	s_and_b32 s17, s11, 0xffff
	s_mov_b32 m0, s10
	; asyncmark
	; wait_asyncmark(0)
	.loc	1 166 9                         ; 05_lds_padding_swizzle.py:166:9
	s_waitcnt vmcnt(0)
	s_barrier
	.loc	1 167 13                        ; 05_lds_padding_swizzle.py:167:13
	ds_read_b128 v[84:87], v66
	ds_read_b128 v[88:91], v66 offset:2176
	ds_read_b128 v[92:95], v66 offset:4352
	ds_read_b128 v[96:99], v66 offset:6528
	.loc	1 168 13                        ; 05_lds_padding_swizzle.py:168:13
	ds_read_b128 v[100:103], v67 offset:8688
	ds_read_b128 v[104:107], v67 offset:10864
	ds_read_b128 v[108:111], v67 offset:13040
	ds_read_b128 v[112:115], v67 offset:15216
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	s_waitcnt lgkmcnt(0)
	s_barrier
	buffer_load_dword v76, s[16:19], 0 offen lds
	s_mov_b32 m0, s34
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_and_b32 s21, s21, 0xffff
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v77, s[16:19], 0 offen lds
	s_mov_b32 m0, s35
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[4:7], v[100:101], v[84:85], v[4:7]
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v78, s[16:19], 0 offen lds
	s_mov_b32 m0, s36
	.loc	1 172 9                         ; 05_lds_padding_swizzle.py:172:9
	s_add_u32 s8, s8, 0x80
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v79, s[16:19], 0 offen lds
	s_mov_b32 m0, s37
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[8:11], v[104:105], v[84:85], v[8:11]
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v80, s[16:19], 0 offen lds
	s_mov_b32 m0, s38
	.loc	1 172 9                         ; 05_lds_padding_swizzle.py:172:9
	s_addc_u32 s9, s9, 0
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v81, s[16:19], 0 offen lds
	s_mov_b32 m0, s39
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[0:3], v[108:109], v[84:85], v[0:3]
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v82, s[16:19], 0 offen lds
	s_mov_b32 m0, s40
	.loc	1 173 9                         ; 05_lds_padding_swizzle.py:173:9
	s_add_u32 s0, s0, 0x80
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v83, s[16:19], 0 offen lds
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_mov_b32 m0, s25
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[60:63], v[112:113], v[84:85], v[60:63]
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	buffer_load_dword v68, s[20:23], 0 offen lds
	s_mov_b32 m0, s26
	.loc	1 173 9                         ; 05_lds_padding_swizzle.py:173:9
	s_addc_u32 s1, s1, 0
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	buffer_load_dword v69, s[20:23], 0 offen lds
	s_mov_b32 m0, s27
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[56:59], v[100:101], v[88:89], v[56:59]
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	buffer_load_dword v70, s[20:23], 0 offen lds
	s_mov_b32 m0, s28
	.loc	1 162 5                         ; 05_lds_padding_swizzle.py:162:5
	s_add_i32 s3, s3, -2
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	buffer_load_dword v71, s[20:23], 0 offen lds
	s_mov_b32 m0, s29
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[52:55], v[104:105], v[88:89], v[52:55]
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	buffer_load_dword v72, s[20:23], 0 offen lds
	s_mov_b32 m0, s30
	.loc	1 162 5                         ; 05_lds_padding_swizzle.py:162:5
	s_cmp_lg_u32 s3, 0
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	buffer_load_dword v73, s[20:23], 0 offen lds
	s_mov_b32 m0, s31
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[48:51], v[108:109], v[88:89], v[48:51]
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	buffer_load_dword v74, s[20:23], 0 offen lds
	s_mov_b32 m0, s33
	s_nop 0
	buffer_load_dword v75, s[20:23], 0 offen lds
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[44:47], v[112:113], v[88:89], v[44:47]
	; asyncmark
	; wait_asyncmark(0)
	.loc	1 166 9                         ; 05_lds_padding_swizzle.py:166:9
	s_waitcnt vmcnt(0)
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[40:43], v[100:101], v[92:93], v[40:43]
	.loc	1 166 9                         ; 05_lds_padding_swizzle.py:166:9
	s_barrier
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	v_mfma_f32_16x16x16_f16 v[36:39], v[104:105], v[92:93], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[108:109], v[92:93], v[32:35]
	v_mfma_f32_16x16x16_f16 v[28:31], v[112:113], v[92:93], v[28:31]
	v_mfma_f32_16x16x16_f16 v[24:27], v[100:101], v[96:97], v[24:27]
	v_mfma_f32_16x16x16_f16 v[20:23], v[104:105], v[96:97], v[20:23]
	v_mfma_f32_16x16x16_f16 v[16:19], v[108:109], v[96:97], v[16:19]
	v_mfma_f32_16x16x16_f16 v[12:15], v[112:113], v[96:97], v[12:15]
	v_mfma_f32_16x16x16_f16 v[4:7], v[102:103], v[86:87], v[4:7]
	v_mfma_f32_16x16x16_f16 v[8:11], v[106:107], v[86:87], v[8:11]
	v_mfma_f32_16x16x16_f16 v[0:3], v[110:111], v[86:87], v[0:3]
	v_mfma_f32_16x16x16_f16 v[60:63], v[114:115], v[86:87], v[60:63]
	v_mfma_f32_16x16x16_f16 v[56:59], v[102:103], v[90:91], v[56:59]
	v_mfma_f32_16x16x16_f16 v[52:55], v[106:107], v[90:91], v[52:55]
	v_mfma_f32_16x16x16_f16 v[48:51], v[110:111], v[90:91], v[48:51]
	v_mfma_f32_16x16x16_f16 v[44:47], v[114:115], v[90:91], v[44:47]
	v_mfma_f32_16x16x16_f16 v[40:43], v[102:103], v[94:95], v[40:43]
	v_mfma_f32_16x16x16_f16 v[36:39], v[106:107], v[94:95], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[110:111], v[94:95], v[32:35]
	v_mfma_f32_16x16x16_f16 v[28:31], v[114:115], v[94:95], v[28:31]
	v_mfma_f32_16x16x16_f16 v[24:27], v[102:103], v[98:99], v[24:27]
	v_mfma_f32_16x16x16_f16 v[20:23], v[106:107], v[98:99], v[20:23]
	v_mfma_f32_16x16x16_f16 v[16:19], v[110:111], v[98:99], v[16:19]
	v_mfma_f32_16x16x16_f16 v[12:15], v[114:115], v[98:99], v[12:15]
	.loc	1 167 13                        ; 05_lds_padding_swizzle.py:167:13
	ds_read_b128 v[84:87], v66
	ds_read_b128 v[88:91], v66 offset:2176
	ds_read_b128 v[92:95], v66 offset:4352
	ds_read_b128 v[96:99], v66 offset:6528
	.loc	1 168 13                        ; 05_lds_padding_swizzle.py:168:13
	ds_read_b128 v[100:103], v67 offset:8688
	ds_read_b128 v[104:107], v67 offset:10864
	ds_read_b128 v[108:111], v67 offset:13040
	ds_read_b128 v[112:115], v67 offset:15216
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	s_waitcnt lgkmcnt(3)
	v_mfma_f32_16x16x16_f16 v[4:7], v[100:101], v[84:85], v[4:7]
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x16_f16 v[8:11], v[104:105], v[84:85], v[8:11]
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x16_f16 v[0:3], v[108:109], v[84:85], v[0:3]
	s_waitcnt lgkmcnt(0)
	v_mfma_f32_16x16x16_f16 v[60:63], v[112:113], v[84:85], v[60:63]
	v_mfma_f32_16x16x16_f16 v[56:59], v[100:101], v[88:89], v[56:59]
	v_mfma_f32_16x16x16_f16 v[52:55], v[104:105], v[88:89], v[52:55]
	v_mfma_f32_16x16x16_f16 v[48:51], v[108:109], v[88:89], v[48:51]
	v_mfma_f32_16x16x16_f16 v[44:47], v[112:113], v[88:89], v[44:47]
	v_mfma_f32_16x16x16_f16 v[40:43], v[100:101], v[92:93], v[40:43]
	v_mfma_f32_16x16x16_f16 v[36:39], v[104:105], v[92:93], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[108:109], v[92:93], v[32:35]
	v_mfma_f32_16x16x16_f16 v[28:31], v[112:113], v[92:93], v[28:31]
	v_mfma_f32_16x16x16_f16 v[24:27], v[100:101], v[96:97], v[24:27]
	v_mfma_f32_16x16x16_f16 v[20:23], v[104:105], v[96:97], v[20:23]
	v_mfma_f32_16x16x16_f16 v[16:19], v[108:109], v[96:97], v[16:19]
	v_mfma_f32_16x16x16_f16 v[12:15], v[112:113], v[96:97], v[12:15]
	v_mfma_f32_16x16x16_f16 v[4:7], v[102:103], v[86:87], v[4:7]
	v_mfma_f32_16x16x16_f16 v[8:11], v[106:107], v[86:87], v[8:11]
	v_mfma_f32_16x16x16_f16 v[0:3], v[110:111], v[86:87], v[0:3]
	v_mfma_f32_16x16x16_f16 v[60:63], v[114:115], v[86:87], v[60:63]
	v_mfma_f32_16x16x16_f16 v[56:59], v[102:103], v[90:91], v[56:59]
	v_mfma_f32_16x16x16_f16 v[52:55], v[106:107], v[90:91], v[52:55]
	v_mfma_f32_16x16x16_f16 v[48:51], v[110:111], v[90:91], v[48:51]
	v_mfma_f32_16x16x16_f16 v[44:47], v[114:115], v[90:91], v[44:47]
	v_mfma_f32_16x16x16_f16 v[40:43], v[102:103], v[94:95], v[40:43]
	v_mfma_f32_16x16x16_f16 v[36:39], v[106:107], v[94:95], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[110:111], v[94:95], v[32:35]
	v_mfma_f32_16x16x16_f16 v[28:31], v[114:115], v[94:95], v[28:31]
	v_mfma_f32_16x16x16_f16 v[24:27], v[102:103], v[98:99], v[24:27]
	v_mfma_f32_16x16x16_f16 v[20:23], v[106:107], v[98:99], v[20:23]
	v_mfma_f32_16x16x16_f16 v[16:19], v[110:111], v[98:99], v[16:19]
	v_mfma_f32_16x16x16_f16 v[12:15], v[114:115], v[98:99], v[12:15]
	.loc	1 162 5                         ; 05_lds_padding_swizzle.py:162:5
	s_cbranch_scc1 .LBB0_3
; %bb.4:                                ; %._crit_edge.loopexit.unr-lcssa
	s_bitcmp1_b32 s2, 5
	s_cselect_b64 s[2:3], -1, 0
	s_and_b64 vcc, exec, s[2:3]
	s_cbranch_vccnz .LBB0_7
	s_branch .LBB0_8
.LBB0_5:
	.loc	1 0 5 is_stmt 0                 ; 05_lds_padding_swizzle.py:0:5
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v33, 0
	v_mov_b32_e32 v0, 0
	v_mov_b32_e32 v2, 0
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v8, 0
	v_mov_b32_e32 v36, 0
	v_mov_b32_e32 v10, 0
	v_mov_b32_e32 v37, 0
	v_mov_b32_e32 v40, 0
	v_mov_b32_e32 v41, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mov_b32_e32 v60, 0
	v_mov_b32_e32 v61, 0
	v_mov_b32_e32 v66, 0
	v_mov_b32_e32 v67, 0
	v_mov_b32_e32 v68, 0
	v_mov_b32_e32 v69, 0
	v_mov_b32_e32 v70, 0
	v_mov_b32_e32 v71, 0
	v_mov_b32_e32 v72, 0
	v_mov_b32_e32 v73, 0
	v_mov_b32_e32 v31, 0
	v_mov_b32_e32 v29, 0
	v_mov_b32_e32 v27, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v19, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v11, 0
	v_mov_b32_e32 v9, 0
	v_mov_b32_e32 v7, 0
	v_mov_b32_e32 v5, 0
	v_mov_b32_e32 v3, 0
	v_mov_b32_e32 v1, 0
	s_branch .LBB0_9
.LBB0_6:
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v14, v15
	v_mov_b32_e32 v13, v15
	v_mov_b32_e32 v12, v15
	v_mov_b32_e32 v19, v15
	v_mov_b32_e32 v18, v15
	v_mov_b32_e32 v17, v15
	v_mov_b32_e32 v16, v15
	v_mov_b32_e32 v23, v15
	v_mov_b32_e32 v22, v15
	v_mov_b32_e32 v21, v15
	v_mov_b32_e32 v20, v15
	v_mov_b32_e32 v27, v15
	v_mov_b32_e32 v26, v15
	v_mov_b32_e32 v25, v15
	v_mov_b32_e32 v24, v15
	v_mov_b32_e32 v31, v15
	v_mov_b32_e32 v30, v15
	v_mov_b32_e32 v29, v15
	v_mov_b32_e32 v28, v15
	v_mov_b32_e32 v35, v15
	v_mov_b32_e32 v34, v15
	v_mov_b32_e32 v33, v15
	v_mov_b32_e32 v32, v15
	v_mov_b32_e32 v39, v15
	v_mov_b32_e32 v38, v15
	v_mov_b32_e32 v37, v15
	v_mov_b32_e32 v36, v15
	v_mov_b32_e32 v43, v15
	v_mov_b32_e32 v42, v15
	v_mov_b32_e32 v41, v15
	v_mov_b32_e32 v40, v15
	v_mov_b32_e32 v47, v15
	v_mov_b32_e32 v46, v15
	v_mov_b32_e32 v45, v15
	v_mov_b32_e32 v44, v15
	v_mov_b32_e32 v51, v15
	v_mov_b32_e32 v50, v15
	v_mov_b32_e32 v49, v15
	v_mov_b32_e32 v48, v15
	v_mov_b32_e32 v55, v15
	v_mov_b32_e32 v54, v15
	v_mov_b32_e32 v53, v15
	v_mov_b32_e32 v52, v15
	v_mov_b32_e32 v59, v15
	v_mov_b32_e32 v58, v15
	v_mov_b32_e32 v57, v15
	v_mov_b32_e32 v56, v15
	v_mov_b32_e32 v63, v15
	v_mov_b32_e32 v62, v15
	v_mov_b32_e32 v61, v15
	v_mov_b32_e32 v60, v15
	v_mov_b32_e32 v3, v15
	v_mov_b32_e32 v2, v15
	v_mov_b32_e32 v1, v15
	v_mov_b32_e32 v0, v15
	v_mov_b32_e32 v11, v15
	v_mov_b32_e32 v10, v15
	v_mov_b32_e32 v9, v15
	v_mov_b32_e32 v8, v15
	v_mov_b32_e32 v7, v15
	v_mov_b32_e32 v6, v15
	v_mov_b32_e32 v5, v15
	v_mov_b32_e32 v4, v15
	s_cbranch_execz .LBB0_8
.LBB0_7:                                ; %.epil.preheader
	.loc	1 163 9 is_stmt 1               ; 05_lds_padding_swizzle.py:163:9
	s_mov_b32 m0, s10
	s_and_b32 s9, s9, 0xffff
	s_mov_b32 s11, 0x27000
	s_mov_b32 s10, 0x7ffffffe
	s_barrier
	buffer_load_dword v76, s[8:11], 0 offen lds
	s_mov_b32 m0, s34
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_and_b32 s1, s1, 0xffff
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v77, s[8:11], 0 offen lds
	s_mov_b32 m0, s35
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_mov_b32 s2, s10
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v78, s[8:11], 0 offen lds
	s_mov_b32 m0, s36
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_mov_b32 s3, s11
	.loc	1 163 9                         ; 05_lds_padding_swizzle.py:163:9
	buffer_load_dword v79, s[8:11], 0 offen lds
	s_mov_b32 m0, s37
	s_nop 0
	buffer_load_dword v80, s[8:11], 0 offen lds
	s_mov_b32 m0, s38
	s_nop 0
	buffer_load_dword v81, s[8:11], 0 offen lds
	s_mov_b32 m0, s39
	s_nop 0
	buffer_load_dword v82, s[8:11], 0 offen lds
	s_mov_b32 m0, s40
	s_nop 0
	buffer_load_dword v83, s[8:11], 0 offen lds
	.loc	1 164 9                         ; 05_lds_padding_swizzle.py:164:9
	s_mov_b32 m0, s25
	s_nop 0
	buffer_load_dword v68, s[0:3], 0 offen lds
	s_mov_b32 m0, s26
	s_nop 0
	buffer_load_dword v69, s[0:3], 0 offen lds
	s_mov_b32 m0, s27
	s_nop 0
	buffer_load_dword v70, s[0:3], 0 offen lds
	s_mov_b32 m0, s28
	s_nop 0
	buffer_load_dword v71, s[0:3], 0 offen lds
	s_mov_b32 m0, s29
	s_nop 0
	buffer_load_dword v72, s[0:3], 0 offen lds
	s_mov_b32 m0, s30
	s_nop 0
	buffer_load_dword v73, s[0:3], 0 offen lds
	s_mov_b32 m0, s31
	s_nop 0
	buffer_load_dword v74, s[0:3], 0 offen lds
	s_mov_b32 m0, s33
	s_nop 0
	buffer_load_dword v75, s[0:3], 0 offen lds
	; asyncmark
	; wait_asyncmark(0)
	.loc	1 166 9                         ; 05_lds_padding_swizzle.py:166:9
	s_waitcnt vmcnt(0)
	s_barrier
	.loc	1 168 13                        ; 05_lds_padding_swizzle.py:168:13
	ds_read_b128 v[68:71], v67 offset:8688
	.loc	1 167 13                        ; 05_lds_padding_swizzle.py:167:13
	ds_read_b128 v[72:75], v66
	ds_read_b128 v[76:79], v66 offset:2176
	.loc	1 168 13                        ; 05_lds_padding_swizzle.py:168:13
	ds_read_b128 v[80:83], v67 offset:10864
	ds_read_b128 v[84:87], v67 offset:13040
	ds_read_b128 v[88:91], v67 offset:15216
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	s_waitcnt lgkmcnt(4)
	v_mfma_f32_16x16x16_f16 v[4:7], v[68:69], v[72:73], v[4:7]
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x16_f16 v[8:11], v[80:81], v[72:73], v[8:11]
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x16_f16 v[0:3], v[84:85], v[72:73], v[0:3]
	s_waitcnt lgkmcnt(0)
	v_mfma_f32_16x16x16_f16 v[60:63], v[88:89], v[72:73], v[60:63]
	v_mfma_f32_16x16x16_f16 v[56:59], v[68:69], v[76:77], v[56:59]
	v_mfma_f32_16x16x16_f16 v[52:55], v[80:81], v[76:77], v[52:55]
	v_mfma_f32_16x16x16_f16 v[48:51], v[84:85], v[76:77], v[48:51]
	v_mfma_f32_16x16x16_f16 v[44:47], v[88:89], v[76:77], v[44:47]
	v_mfma_f32_16x16x16_f16 v[4:7], v[70:71], v[74:75], v[4:7]
	v_mfma_f32_16x16x16_f16 v[8:11], v[82:83], v[74:75], v[8:11]
	v_mfma_f32_16x16x16_f16 v[0:3], v[86:87], v[74:75], v[0:3]
	v_mfma_f32_16x16x16_f16 v[60:63], v[90:91], v[74:75], v[60:63]
	v_mfma_f32_16x16x16_f16 v[56:59], v[70:71], v[78:79], v[56:59]
	v_mfma_f32_16x16x16_f16 v[52:55], v[82:83], v[78:79], v[52:55]
	v_mfma_f32_16x16x16_f16 v[48:51], v[86:87], v[78:79], v[48:51]
	v_mfma_f32_16x16x16_f16 v[44:47], v[90:91], v[78:79], v[44:47]
	.loc	1 167 13                        ; 05_lds_padding_swizzle.py:167:13
	ds_read_b128 v[72:75], v66 offset:4352
	ds_read_b128 v[76:79], v66 offset:6528
	.loc	1 170 15                        ; 05_lds_padding_swizzle.py:170:15
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x16_f16 v[40:43], v[68:69], v[72:73], v[40:43]
	v_mfma_f32_16x16x16_f16 v[36:39], v[80:81], v[72:73], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[84:85], v[72:73], v[32:35]
	v_mfma_f32_16x16x16_f16 v[28:31], v[88:89], v[72:73], v[28:31]
	s_waitcnt lgkmcnt(0)
	v_mfma_f32_16x16x16_f16 v[24:27], v[68:69], v[76:77], v[24:27]
	v_mfma_f32_16x16x16_f16 v[20:23], v[80:81], v[76:77], v[20:23]
	v_mfma_f32_16x16x16_f16 v[16:19], v[84:85], v[76:77], v[16:19]
	v_mfma_f32_16x16x16_f16 v[12:15], v[88:89], v[76:77], v[12:15]
	v_mfma_f32_16x16x16_f16 v[40:43], v[70:71], v[74:75], v[40:43]
	v_mfma_f32_16x16x16_f16 v[36:39], v[82:83], v[74:75], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[86:87], v[74:75], v[32:35]
	v_mfma_f32_16x16x16_f16 v[28:31], v[90:91], v[74:75], v[28:31]
	v_mfma_f32_16x16x16_f16 v[24:27], v[70:71], v[78:79], v[24:27]
	v_mfma_f32_16x16x16_f16 v[20:23], v[82:83], v[78:79], v[20:23]
	v_mfma_f32_16x16x16_f16 v[16:19], v[86:87], v[78:79], v[16:19]
	v_mfma_f32_16x16x16_f16 v[12:15], v[90:91], v[78:79], v[12:15]
.LBB0_8:                                ; %._crit_edge.loopexit
	.loc	1 175 9                         ; 05_lds_padding_swizzle.py:175:9
	v_cvt_f16_f32_e32 v72, v5
	v_cvt_f16_f32_e32 v74, v6
	v_cvt_f16_f32_e32 v75, v7
	v_cvt_f16_f32_e32 v70, v9
	v_cvt_f16_f32_e32 v76, v10
	v_cvt_f16_f32_e32 v77, v11
	v_cvt_f16_f32_e32 v68, v1
	v_cvt_f16_f32_e32 v78, v2
	v_cvt_f16_f32_e32 v79, v3
	v_cvt_f16_f32_e32 v67, v60
	v_cvt_f16_f32_e32 v62, v62
	v_cvt_f16_f32_e32 v63, v63
	v_cvt_f16_f32_e32 v60, v57
	v_cvt_f16_f32_e32 v58, v58
	v_cvt_f16_f32_e32 v59, v59
	v_cvt_f16_f32_e32 v57, v52
	v_cvt_f16_f32_e32 v54, v54
	v_cvt_f16_f32_e32 v55, v55
	v_cvt_f16_f32_e32 v52, v49
	v_cvt_f16_f32_e32 v50, v50
	v_cvt_f16_f32_e32 v51, v51
	v_cvt_f16_f32_e32 v49, v44
	v_cvt_f16_f32_e32 v46, v46
	v_cvt_f16_f32_e32 v47, v47
	v_cvt_f16_f32_e32 v44, v41
	v_cvt_f16_f32_e32 v42, v42
	v_cvt_f16_f32_e32 v43, v43
	v_cvt_f16_f32_e32 v41, v36
	v_cvt_f16_f32_e32 v38, v38
	v_cvt_f16_f32_e32 v39, v39
	v_cvt_f16_f32_e32 v11, v34
	v_cvt_f16_f32_e32 v80, v35
	v_cvt_f16_f32_e32 v36, v28
	v_cvt_f16_f32_e32 v9, v30
	v_cvt_f16_f32_e32 v28, v31
	v_cvt_f16_f32_e32 v35, v24
	v_cvt_f16_f32_e32 v7, v26
	v_cvt_f16_f32_e32 v24, v27
	v_cvt_f16_f32_e32 v34, v20
	v_cvt_f16_f32_e32 v5, v22
	v_cvt_f16_f32_e32 v20, v23
	v_cvt_f16_f32_e32 v3, v18
	v_cvt_f16_f32_e32 v1, v14
	v_cvt_f16_f32_e32 v14, v15
	v_cvt_f16_f32_e32 v15, v19
	v_cvt_f16_f32_e32 v73, v4
	v_cvt_f16_f32_e32 v71, v8
	v_cvt_f16_f32_e32 v69, v0
	v_cvt_f16_f32_e32 v66, v61
	v_cvt_f16_f32_e32 v61, v56
	v_cvt_f16_f32_e32 v56, v53
	v_cvt_f16_f32_e32 v53, v48
	v_cvt_f16_f32_e32 v48, v45
	v_cvt_f16_f32_e32 v45, v40
	v_cvt_f16_f32_e32 v40, v37
	v_cvt_f16_f32_e32 v37, v32
	v_cvt_f16_f32_e32 v10, v33
	v_cvt_f16_f32_e32 v8, v29
	v_cvt_f16_f32_e32 v6, v25
	v_cvt_f16_f32_e32 v4, v21
	v_cvt_f16_f32_e32 v2, v16
	v_cvt_f16_f32_e32 v0, v17
	v_cvt_f16_f32_e32 v33, v12
	v_cvt_f16_f32_e32 v32, v13
	.loc	1 160 11                        ; 05_lds_padding_swizzle.py:160:11
	v_pack_b32_f16 v1, v1, v14
	v_pack_b32_f16 v3, v3, v15
	v_pack_b32_f16 v5, v5, v20
	v_pack_b32_f16 v7, v7, v24
	v_pack_b32_f16 v9, v9, v28
	v_pack_b32_f16 v11, v11, v80
	v_pack_b32_f16 v13, v38, v39
	v_pack_b32_f16 v15, v42, v43
	v_pack_b32_f16 v17, v46, v47
	v_pack_b32_f16 v19, v50, v51
	v_pack_b32_f16 v21, v54, v55
	v_pack_b32_f16 v25, v58, v59
	v_pack_b32_f16 v27, v62, v63
	v_pack_b32_f16 v29, v78, v79
	v_pack_b32_f16 v31, v76, v77
	v_pack_b32_f16 v23, v74, v75
.LBB0_9:                                ; %Flow219
	.loc	1 0 11 is_stmt 0                ; 05_lds_padding_swizzle.py:0:11
	s_load_dword s0, s[4:5], 0x2c
	s_lshr_b32 s1, s7, 6
	.loc	1 179 15 is_stmt 1              ; 05_lds_padding_swizzle.py:179:15
	s_lshl_b32 s1, s1, 3
	v_and_or_b32 v12, s1, 16, v65
	.loc	1 180 15                        ; 05_lds_padding_swizzle.py:180:15
	v_lshrrev_b32_e32 v20, 2, v64
	.loc	1 181 22                        ; 05_lds_padding_swizzle.py:181:22
	s_waitcnt lgkmcnt(0)
	s_mul_i32 s2, s24, s0
	.loc	1 181 14 is_stmt 0              ; 05_lds_padding_swizzle.py:181:14
	s_ashr_i32 s3, s2, 31
	s_lshl_b64 s[2:3], s[2:3], 1
	s_add_u32 s1, s12, s2
	s_addc_u32 s4, s13, s3
	s_ashr_i32 s7, s6, 31
	.loc	1 180 15 is_stmt 1              ; 05_lds_padding_swizzle.py:180:15
	v_and_b32_e32 v38, 28, v20
	.loc	1 181 14                        ; 05_lds_padding_swizzle.py:181:14
	s_lshl_b64 s[2:3], s[6:7], 1
	.loc	1 179 15                        ; 05_lds_padding_swizzle.py:179:15
	v_or_b32_e32 v14, 32, v12
	v_or_b32_e32 v16, 64, v12
	v_or_b32_e32 v18, 0x60, v12
	.loc	1 180 15                        ; 05_lds_padding_swizzle.py:180:15
	v_or_b32_e32 v39, 32, v38
	v_or_b32_e32 v42, 64, v38
	v_or_b32_e32 v43, 0x60, v38
	.loc	1 181 14                        ; 05_lds_padding_swizzle.py:181:14
	s_add_u32 s16, s1, s2
	.loc	1 182 17                        ; 05_lds_padding_swizzle.py:182:17
	v_mul_lo_u32 v20, v12, s0
	.loc	1 183 15                        ; 05_lds_padding_swizzle.py:183:15
	v_cmp_gt_i32_e64 s[10:11], s14, v12
	.loc	1 183 40 is_stmt 0              ; 05_lds_padding_swizzle.py:183:40
	v_cmp_gt_i32_e64 s[6:7], s15, v38
	.loc	1 181 14 is_stmt 1              ; 05_lds_padding_swizzle.py:181:14
	s_addc_u32 s17, s4, s3
	.loc	1 182 17                        ; 05_lds_padding_swizzle.py:182:17
	v_mul_lo_u32 v46, v14, s0
	v_mul_lo_u32 v47, v16, s0
	v_mul_lo_u32 v50, v18, s0
	.loc	1 183 15                        ; 05_lds_padding_swizzle.py:183:15
	v_cmp_gt_i32_e64 s[12:13], s14, v14
	v_cmp_gt_i32_e64 s[8:9], s14, v16
	v_cmp_gt_i32_e32 vcc, s14, v18
	.loc	1 183 40 is_stmt 0              ; 05_lds_padding_swizzle.py:183:40
	v_cmp_gt_i32_e64 s[4:5], s15, v39
	v_cmp_gt_i32_e64 s[2:3], s15, v42
	v_cmp_gt_i32_e64 s[0:1], s15, v43
	.loc	1 184 5 is_stmt 1               ; 05_lds_padding_swizzle.py:184:5
	s_mov_b32 s20, 0x5040100
	v_add_lshl_u32 v12, v38, v20, 1
	v_bfrev_b32_e32 v51, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[14:15], s[10:11], s[6:7]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	s_and_b32 s17, s17, 0xffff
	s_mov_b32 s19, 0x27000
	s_mov_b32 s18, 0x7ffffffe
	v_perm_b32 v22, v72, v73, s20
	v_cndmask_b32_e64 v12, v51, v12, s[14:15]
	buffer_store_dwordx2 v[22:23], v12, s[16:19], 0 offen
	v_add_lshl_u32 v12, v39, v20, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[14:15], s[10:11], s[4:5]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v30, v70, v71, s20
	v_cndmask_b32_e64 v12, v51, v12, s[14:15]
	buffer_store_dwordx2 v[30:31], v12, s[16:19], 0 offen
	v_add_lshl_u32 v12, v42, v20, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[14:15], s[10:11], s[2:3]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v28, v68, v69, s20
	v_cndmask_b32_e64 v12, v51, v12, s[14:15]
	buffer_store_dwordx2 v[28:29], v12, s[16:19], 0 offen
	v_add_lshl_u32 v12, v43, v20, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[10:11], s[10:11], s[0:1]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v26, v66, v67, s20
	v_cndmask_b32_e64 v12, v51, v12, s[10:11]
	buffer_store_dwordx2 v[26:27], v12, s[16:19], 0 offen
	v_add_lshl_u32 v12, v46, v38, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[10:11], s[12:13], s[6:7]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v24, v60, v61, s20
	v_cndmask_b32_e64 v12, v51, v12, s[10:11]
	buffer_store_dwordx2 v[24:25], v12, s[16:19], 0 offen
	v_add_lshl_u32 v12, v39, v46, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[10:11], s[12:13], s[4:5]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v20, v56, v57, s20
	v_cndmask_b32_e64 v12, v51, v12, s[10:11]
	buffer_store_dwordx2 v[20:21], v12, s[16:19], 0 offen
	v_add_lshl_u32 v12, v42, v46, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[10:11], s[12:13], s[2:3]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v18, v52, v53, s20
	v_cndmask_b32_e64 v12, v51, v12, s[10:11]
	buffer_store_dwordx2 v[18:19], v12, s[16:19], 0 offen
	v_add_lshl_u32 v12, v43, v46, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[10:11], s[12:13], s[0:1]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v16, v48, v49, s20
	v_cndmask_b32_e64 v12, v51, v12, s[10:11]
	buffer_store_dwordx2 v[16:17], v12, s[16:19], 0 offen
	v_add_lshl_u32 v12, v47, v38, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[10:11], s[8:9], s[6:7]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v14, v44, v45, s20
	v_cndmask_b32_e64 v12, v51, v12, s[10:11]
	buffer_store_dwordx2 v[14:15], v12, s[16:19], 0 offen
	v_add_lshl_u32 v14, v39, v47, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[10:11], s[8:9], s[4:5]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v12, v40, v41, s20
	v_cndmask_b32_e64 v14, v51, v14, s[10:11]
	buffer_store_dwordx2 v[12:13], v14, s[16:19], 0 offen
	v_add_lshl_u32 v12, v42, v47, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[10:11], s[8:9], s[2:3]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v10, v10, v37, s20
	v_cndmask_b32_e64 v12, v51, v12, s[10:11]
	buffer_store_dwordx2 v[10:11], v12, s[16:19], 0 offen
	v_add_lshl_u32 v10, v43, v47, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[8:9], s[8:9], s[0:1]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v8, v8, v36, s20
	v_cndmask_b32_e64 v10, v51, v10, s[8:9]
	buffer_store_dwordx2 v[8:9], v10, s[16:19], 0 offen
	v_add_lshl_u32 v8, v50, v38, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[6:7], vcc, s[6:7]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v6, v6, v35, s20
	v_cndmask_b32_e64 v8, v51, v8, s[6:7]
	buffer_store_dwordx2 v[6:7], v8, s[16:19], 0 offen
	v_add_lshl_u32 v6, v39, v50, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[4:5], vcc, s[4:5]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v2, v0, v2, s20
	v_add_lshl_u32 v0, v42, v50, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 s[2:3], vcc, s[2:3]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v4, v4, v34, s20
	v_cndmask_b32_e64 v6, v51, v6, s[4:5]
	v_cndmask_b32_e64 v0, v51, v0, s[2:3]
	buffer_store_dwordx2 v[4:5], v6, s[16:19], 0 offen
	buffer_store_dwordx2 v[2:3], v0, s[16:19], 0 offen
	v_add_lshl_u32 v2, v43, v50, 1
	.loc	1 183 14                        ; 05_lds_padding_swizzle.py:183:14
	s_and_b64 vcc, vcc, s[0:1]
	.loc	1 184 5                         ; 05_lds_padding_swizzle.py:184:5
	v_perm_b32 v0, v32, v33, s20
	v_cndmask_b32_e32 v2, v51, v2, vcc
	buffer_store_dwordx2 v[0:1], v2, s[16:19], 0 offen
	.loc	1 108 1                         ; 05_lds_padding_swizzle.py:108:1
	s_endpgm
.Ltmp7:
.Lfunc_end0:
	.size	v3_lds_padding, .Lfunc_end0-v3_lds_padding
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel v3_lds_padding
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 320
		.amdhsa_user_sgpr_count 16
		.amdhsa_user_sgpr_dispatch_ptr 1
		.amdhsa_user_sgpr_queue_ptr 1
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 1
		.amdhsa_user_sgpr_kernarg_preload_length 8
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 1
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 116
		.amdhsa_next_free_sgpr 41
		.amdhsa_accum_offset 116
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_xnack_mask 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
                                        ; -- End function
	.set .Lv3_lds_padding.num_vgpr, 116
	.set .Lv3_lds_padding.num_agpr, 0
	.set .Lv3_lds_padding.numbered_sgpr, 41
	.set .Lv3_lds_padding.num_named_barrier, 0
	.set .Lv3_lds_padding.private_seg_size, 0
	.set .Lv3_lds_padding.uses_vcc, 1
	.set .Lv3_lds_padding.uses_flat_scratch, 0
	.set .Lv3_lds_padding.has_dyn_sized_stack, 0
	.set .Lv3_lds_padding.has_recursion, 0
	.set .Lv3_lds_padding.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 4852
; TotalNumSgprs: 47
; NumVgprs: 116
; NumAgprs: 0
; TotalNumVgprs: 116
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 5
; VGPRBlocks: 14
; NumSGPRsForWavesPerEU: 47
; NumVGPRsForWavesPerEU: 116
; AccumOffset: 116
; Occupancy: 4
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 16
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 2
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 28
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
	.text
	.section	.debug_abbrev,"",@progbits
	.byte	1                               ; Abbreviation Code
	.byte	17                              ; DW_TAG_compile_unit
	.byte	1                               ; DW_CHILDREN_yes
	.byte	37                              ; DW_AT_producer
	.byte	14                              ; DW_FORM_strp
	.byte	19                              ; DW_AT_language
	.byte	5                               ; DW_FORM_data2
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	16                              ; DW_AT_stmt_list
	.byte	23                              ; DW_FORM_sec_offset
	.byte	27                              ; DW_AT_comp_dir
	.byte	14                              ; DW_FORM_strp
	.ascii	"\341\177"                      ; DW_AT_APPLE_optimized
	.byte	25                              ; DW_FORM_flag_present
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	2                               ; Abbreviation Code
	.byte	46                              ; DW_TAG_subprogram
	.byte	0                               ; DW_CHILDREN_no
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	32                              ; DW_AT_inline
	.byte	11                              ; DW_FORM_data1
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	3                               ; Abbreviation Code
	.byte	46                              ; DW_TAG_subprogram
	.byte	1                               ; DW_CHILDREN_yes
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	49                              ; DW_AT_abstract_origin
	.byte	19                              ; DW_FORM_ref4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	4                               ; Abbreviation Code
	.byte	29                              ; DW_TAG_inlined_subroutine
	.byte	0                               ; DW_CHILDREN_no
	.byte	49                              ; DW_AT_abstract_origin
	.byte	19                              ; DW_FORM_ref4
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	88                              ; DW_AT_call_file
	.byte	11                              ; DW_FORM_data1
	.byte	89                              ; DW_AT_call_line
	.byte	11                              ; DW_FORM_data1
	.byte	87                              ; DW_AT_call_column
	.byte	11                              ; DW_FORM_data1
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	5                               ; Abbreviation Code
	.byte	29                              ; DW_TAG_inlined_subroutine
	.byte	0                               ; DW_CHILDREN_no
	.byte	49                              ; DW_AT_abstract_origin
	.byte	19                              ; DW_FORM_ref4
	.byte	85                              ; DW_AT_ranges
	.byte	23                              ; DW_FORM_sec_offset
	.byte	88                              ; DW_AT_call_file
	.byte	11                              ; DW_FORM_data1
	.byte	89                              ; DW_AT_call_line
	.byte	11                              ; DW_FORM_data1
	.byte	87                              ; DW_AT_call_column
	.byte	11                              ; DW_FORM_data1
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	0                               ; EOM(3)
	.section	.debug_info,"",@progbits
.Lcu_begin0:
	.long	.Ldebug_info_end0-.Ldebug_info_start0 ; Length of Unit
.Ldebug_info_start0:
	.short	4                               ; DWARF version number
	.long	.debug_abbrev                   ; Offset Into Abbrev. Section
	.byte	8                               ; Address Size (in bytes)
	.byte	1                               ; Abbrev [1] 0xb:0x58 DW_TAG_compile_unit
	.long	.Linfo_string0                  ; DW_AT_producer
	.short	2                               ; DW_AT_language
	.long	.Linfo_string1                  ; DW_AT_name
	.long	.Lline_table_start0             ; DW_AT_stmt_list
	.long	.Linfo_string2                  ; DW_AT_comp_dir
                                        ; DW_AT_APPLE_optimized
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
	.byte	2                               ; Abbrev [2] 0x2a:0x6 DW_TAG_subprogram
	.long	.Linfo_string3                  ; DW_AT_name
	.byte	1                               ; DW_AT_inline
	.byte	3                               ; Abbrev [3] 0x30:0x32 DW_TAG_subprogram
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
	.long	42                              ; DW_AT_abstract_origin
	.byte	4                               ; Abbrev [4] 0x41:0x14 DW_TAG_inlined_subroutine
	.long	42                              ; DW_AT_abstract_origin
	.quad	.Ltmp1                          ; DW_AT_low_pc
	.long	.Ltmp2-.Ltmp1                   ; DW_AT_high_pc
	.byte	1                               ; DW_AT_call_file
	.byte	127                             ; DW_AT_call_line
	.byte	17                              ; DW_AT_call_column
	.byte	5                               ; Abbrev [5] 0x55:0xc DW_TAG_inlined_subroutine
	.long	42                              ; DW_AT_abstract_origin
	.long	.Ldebug_ranges0                 ; DW_AT_ranges
	.byte	1                               ; DW_AT_call_file
	.byte	162                             ; DW_AT_call_line
	.byte	23                              ; DW_AT_call_column
	.byte	0                               ; End Of Children Mark
	.byte	0                               ; End Of Children Mark
.Ldebug_info_end0:
	.section	.debug_ranges,"",@progbits
.Ldebug_ranges0:
	.quad	.Ltmp3-.Lfunc_begin0
	.quad	.Ltmp4-.Lfunc_begin0
	.quad	.Ltmp5-.Lfunc_begin0
	.quad	.Ltmp6-.Lfunc_begin0
	.quad	0
	.quad	0
	.section	.debug_str,"MS",@progbits,1
.Linfo_string0:
	.asciz	"triton"                        ; string offset=0 ; triton
.Linfo_string1:
	.asciz	"05_lds_padding_swizzle.py"     ; string offset=7 ; 05_lds_padding_swizzle.py
.Linfo_string2:
	.asciz	"/root"                         ; string offset=33 ; /root
.Linfo_string3:
	.asciz	"v3_lds_padding"                ; string offset=39 ; v3_lds_padding
	.section	".note.GNU-stack","",@progbits
	.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
      - .offset:         64
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         68
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         72
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         76
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         78
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         80
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         82
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         84
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         86
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         104
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         112
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         120
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         128
        .size:           2
        .value_kind:     hidden_grid_dims
      - .offset:         144
        .size:           8
        .value_kind:     hidden_hostcall_buffer
      - .offset:         152
        .size:           8
        .value_kind:     hidden_multigrid_sync_arg
      - .offset:         160
        .size:           8
        .value_kind:     hidden_heap_v1
      - .offset:         168
        .size:           8
        .value_kind:     hidden_default_queue
      - .offset:         176
        .size:           8
        .value_kind:     hidden_completion_action
      - .offset:         184
        .size:           4
        .value_kind:     hidden_dynamic_lds_size
      - .offset:         264
        .size:           8
        .value_kind:     hidden_queue_ptr
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 320
    .max_flat_workgroup_size: 256
    .name:           v3_lds_padding
    .private_segment_fixed_size: 0
    .sgpr_count:     47
    .sgpr_spill_count: 0
    .symbol:         v3_lds_padding.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     116
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgpu9.42-amd-amdhsa-unknown-gfx942
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
	.section	.debug_line,"",@progbits
.Lline_table_start0:
